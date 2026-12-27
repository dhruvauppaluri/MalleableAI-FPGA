"""Greedy decoding of Qwen3-0.6B on one NVIDIA GPU, one text at a time: the comparison for the FPGA card.

  python tools/gpu/decode_speed.py CHECKPOINT --out RESULT.json [--texts chat,code] [--precision bf16 fp32]

Needs PyTorch, NumPy and safetensors, no network. A whole step (28 layers, head, choice of the token) is
one captured CUDA graph that feeds itself, so Python adds nothing between tokens. It is still PyTorch: software made for
inference can be faster, so the result is what this program reaches, not the most that the GPU can do.

Three results:
  read     GB/s the GPU reaches when it only reads (matrix times vector, 2 GB).
  speed    tokens a second for each text, from the first new token to the last, as the card is measured.
  model    seconds a token = fixed + bytes / bandwidth. The same steps run in 16 bits and in 32, which reads twice the bytes;
           the two times give both unknowns. ``equal`` then says what this GPU would do at another bandwidth.
The last is a calculation from two measurements. Report it as an estimate, never as a measured speed.
"""
import argparse
import json
from pathlib import Path
import subprocess
import threading
import time

import torch
from safetensors import safe_open
from torch.nn.functional import linear, scaled_dot_product_attention, silu

CARD_USED, CARD_PEAK = 256e9, 460e9          # bytes a second: 32 ports x 32 bytes x 250 MHz; both HBM stacks


class Qwen3:
    """The checkpoint as plain tensors, with a fixed cache of ``room`` positions."""

    def __init__(self, checkpoint, dtype, room):
        self.config = c = json.loads((Path(checkpoint) / 'config.json').read_text())
        self.weights, self.dtype, self.room = {}, dtype, room
        for name in Path(checkpoint).glob('*.safetensors'):
            with safe_open(name, 'pt') as file:
                for key in file.keys():
                    if key != 'lm_head.weight' or not c['tie_word_embeddings']:
                        self.weights[key.removeprefix('model.')] = file.get_tensor(key).to('cuda', dtype)
        for i in range(c['num_hidden_layers']):         # matrices with the same input become one, as in fast GPU software
            for joined, names in (('self_attn.qkv', ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj')), ('mlp.two', ('mlp.gate_proj', 'mlp.up_proj'))):
                self.weights[f'layers.{i}.{joined}'] = torch.cat([self.weights.pop(f'layers.{i}.{n}.weight') for n in names])
        self.table = self.weights['embed_tokens.weight']
        self.head = self.weights.get('lm_head.weight', self.table)
        self.bytes = sum(w.numel() * w.element_size() for k, w in self.weights.items() if k != 'embed_tokens.weight')
        self.bytes += self.head.numel() * self.head.element_size() if self.head is self.table else 0
        n, d = c['num_key_value_heads'], c['head_dim']
        self.keys, self.values = (torch.zeros(c['num_hidden_layers'], 1, n, room, d, dtype=dtype, device='cuda') for _ in range(2))
        self.bytes += 2 * self.keys.numel() * self.keys.element_size()          # attention reads the whole cache
        angle = torch.arange(room, device='cuda')[:, None] / c['rope_theta'] ** (torch.arange(0, d, 2, device='cuda') / d)
        angle = torch.cat([angle, angle], -1)
        self.cos, self.sin = angle.cos().to(dtype), angle.sin().to(dtype)
        self.columns = torch.arange(room, device='cuda')

    def norm(self, x, key):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.config['rms_norm_eps'])).to(self.dtype) * self.weights[key]

    def step(self, tokens, places):
        """Logits after the last of ``tokens``, which stand at ``places``."""
        c, w = self.config, self.weights
        heads, pairs, size = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        x, count = self.table[tokens][None], len(tokens)
        cos, sin = self.cos[places], self.sin[places]
        seen = (self.columns[None] <= places[:, None]).repeat(c['num_attention_heads'] // c['num_key_value_heads'], 1)[None, None]

        def turn(v):
            half = torch.cat([-v[..., size // 2:], v[..., :size // 2]], -1)
            return v * cos + half * sin
        for i in range(c['num_hidden_layers']):
            at = f'layers.{i}.'
            h = self.norm(x, at + 'input_layernorm.weight')
            q, k, v = linear(h, w[at + 'self_attn.qkv']).view(1, count, heads + 2 * pairs, size).split([heads, pairs, pairs], 2)
            q, k = turn(self.norm(q, at + 'self_attn.q_norm.weight').transpose(1, 2)), turn(self.norm(k, at + 'self_attn.k_norm.weight').transpose(1, 2))
            self.keys[i].index_copy_(2, places, k)
            self.values[i].index_copy_(2, places, v.transpose(1, 2))
            # The heads that share keys are more queries of one head: nothing is copied.
            y = scaled_dot_product_attention(q.reshape(1, pairs, heads // pairs * count, size), self.keys[i], self.values[i], attn_mask=seen)
            x = x + linear(y.reshape(1, heads, count, size).transpose(1, 2).reshape(1, count, heads * size), w[at + 'self_attn.o_proj.weight'])
            h = self.norm(x, at + 'post_attention_layernorm.weight')
            gate, up = linear(h, w[at + 'mlp.two']).chunk(2, -1)
            x = x + linear(silu(gate) * up, w[at + 'mlp.down_proj.weight'])
        return linear(self.norm(x[:, -1], 'norm.weight'), self.head)[0]

    def record(self, fused):
        """One captured step that reads and writes ``token``, ``place`` and ``text``."""
        step = torch.compile(self.step, dynamic=False) if fused else self.step
        self.token, self.place = torch.zeros(1, dtype=torch.long, device='cuda'), torch.zeros(1, dtype=torch.long, device='cuda')
        self.text = torch.zeros(self.room, dtype=torch.long, device='cuda')

        def once():
            self.token.copy_(step(self.token, self.place).argmax(-1, keepdim=True))
            self.place.add_(1)
            self.text.index_copy_(0, self.place, self.token)
        for _ in range(3):
            once()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            once()

    def generate(self, prompt, count):
        """The text's new tokens, and the seconds from the first of them to the last."""
        tokens = torch.tensor(prompt, device='cuda')
        first = self.step(tokens, torch.arange(len(prompt), device='cuda')).argmax(-1, keepdim=True)
        self.token.copy_(first)
        self.place.fill_(len(prompt))
        self.text.index_copy_(0, self.place, first)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(count - 1):
            self.graph.replay()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        return self.text[len(prompt):len(prompt) + count].tolist(), seconds


def read_speed(dtype=torch.float16, size=2 * 10**9):
    """Bytes a second of a matrix times a vector, the best of five."""
    wide = 4096
    matrix = torch.ones(size // (wide * torch.zeros(1, dtype=dtype).element_size()), wide, dtype=dtype, device='cuda')
    vector, best = torch.ones(wide, dtype=dtype, device='cuda'), 0
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            matrix @ vector
        torch.cuda.synchronize()
        best = max(best, 20 * matrix.numel() * matrix.element_size() / (time.perf_counter() - start))
    return best


class Power:
    """Board power in watts, asked of nvidia-smi while a block runs."""

    def __enter__(self):
        self.watts, self.stop = [], threading.Event()

        def ask():
            while not self.stop.is_set():
                try:
                    out = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=power.draw', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
                    self.watts.append(float(out.stdout))
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
                self.stop.wait(0.2)
        self.thread = threading.Thread(target=ask)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def mean(self):
        inside = self.watts[1:]
        return round(sum(inside) / len(inside), 1) if inside else None


def fit(small, large):
    """(fixed seconds, bytes a second) from two (bytes, seconds)."""
    rate = (large[0] - small[0]) / (large[1] - small[1])
    return small[1] - small[0] / rate, rate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path(__file__).with_name('texts.json'))
    parser.add_argument('--texts', help='names, with commas between; default all')
    parser.add_argument('--precision', nargs='+', choices=('fp16', 'bf16', 'fp32'), help='default: bf16, or fp16 on a GPU without it, and fp32')
    parser.add_argument('--room', type=int, default=512, help='positions of the cache; attention always reads all of them')
    parser.add_argument('--compile', action='store_true', help='through torch.compile; slower on an RTX 5070 Ti Laptop, 146 against 168 tokens/s')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--peak', type=float, help="the GPU's published memory bandwidth in GB/s, for the share it reaches")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    half = 'bf16' if torch.cuda.get_device_capability(0) >= (8, 0) else 'fp16'
    args.precision = args.precision or [half, 'fp32']
    names = args.texts.split(',') if args.texts else list(data)
    report = dict(compiled=args.compile, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, room=args.room, peak_GBs=args.peak, precision={})
    with torch.inference_mode():
        report['read_GBs'] = round(read_speed() / 1e9, 1)
        torch.cuda.empty_cache()
        for precision in args.precision:
            model = Qwen3(args.checkpoint, dict(fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32)[precision], args.room)
            model.record(args.compile)
            rows, seconds, steps = {}, 0, 0
            with Power() as power:
                for name in names:
                    prompt, wanted = data[name]['prompt'], data[name]['output']
                    count = min(len(wanted), args.room - len(prompt))
                    runs = [model.generate(prompt, count) for _ in range(args.repeats)]
                    assert all(run[0] == runs[0][0] for run in runs), name
                    middle = sorted(run[1] for run in runs)[args.repeats // 2]
                    same = next((i for i, (a, b) in enumerate(zip(runs[0][0], wanted)) if a != b), count)
                    rows[name] = dict(prompt=len(prompt), tokens=count, tokens_s=round((count - 1) / middle, 1), same_as_card=same, text=runs[0][0])
                    seconds, steps = seconds + middle, steps + count - 1
            each = seconds / steps
            report['precision'][precision] = dict(bytes=model.bytes, tokens_s=round(steps / seconds, 1), ms=round(each * 1e3, 4), watts=power.mean(),
                                                  joules_a_token=round(power.mean() * each, 3) if power.mean() else None, texts=rows)
            print(precision, report['precision'][precision]['tokens_s'], 'tokens/s,', power.mean(), 'W', flush=True)
            del model
            torch.cuda.empty_cache()
    if {half, 'fp32'} <= set(report['precision']):
        half, full = (report['precision'][p] for p in (half, 'fp32'))
        fixed, rate = fit((half['bytes'], half['ms'] / 1e3), (full['bytes'], full['ms'] / 1e3))
        report['model'] = dict(fixed_ms=round(fixed * 1e3, 4), reached_GBs=round(rate / 1e9, 1))
        share = rate / 1e9 / args.peak if args.peak else 1
        report['equal'] = {}
        for label, limit in (('256 GB/s, what the card uses', CARD_USED), ('460 GB/s, what its HBM could do', CARD_PEAK)):
            report['equal'][label] = {kind: round(1 / (fixed + size / (limit * share)), 1) for kind, size in (('16 bits', half['bytes']), ('int8, if as well used', half['bytes'] / 2))}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != 'precision'}, indent=1))


if __name__ == '__main__':
    main()

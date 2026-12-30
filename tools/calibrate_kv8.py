"""Shifts of the 8-bit key and value cache (ADR-0019) for a local Qwen3 checkpoint.

Runs calibration texts through the floating-point model, takes the largest key (after
RoPE) and value of every channel, and picks for each the smallest power-of-two step
whose 127 steps cover it with a margin. Key channels are written in the hardware's
adjacent-pair rotary order. Values are never rotated and keep the checkpoint's order,
as compiler/scaled_integer.py keeps their weights. No downloads; the texts are local files.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
import transformers.models.qwen3.modeling_qwen3 as modeling

from compiler.kv8 import MAX_SHIFT


def rotary_order(head_dim):
    """Old channel at each new place: half-split pairs become neighbours."""
    return np.arange(head_dim).reshape(2, -1).T.reshape(-1)


def shifts_of(peaks, margins):
    """Largest keys and values (layers x 2 x heads x channels, checkpoint order) to shifts as the decoder reads them."""
    steps = peaks * 65536 * np.asarray(margins)[:, None, None] / 127
    shifts = np.ceil(np.log2(np.maximum(steps, 1))).astype(np.uint8)
    shifts[:, 0] = shifts[:, 0][..., rotary_order(shifts.shape[-1])]
    if shifts.max() > MAX_SHIFT:
        raise ValueError('a channel needs a larger shift than the hardware has')
    return shifts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path, help='.npy file; a .json with its origin lies next to it')
    parser.add_argument('texts', type=Path, nargs='+')
    parser.add_argument('--tokens', type=int, default=1024)
    parser.add_argument('--key-margin', type=float, default=1.1)
    parser.add_argument('--value-margin', type=float, default=1.1)
    args = parser.parse_args()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation='eager').to(device).eval()
    config = model.config
    peaks = torch.zeros(config.num_hidden_layers, 2, config.num_key_value_heads, config.head_dim, device=device)
    plain = modeling.eager_attention_forward

    def observed(module, query, key, value, *rest, **options):
        for part, tensor in enumerate((key, value)):
            peak = peaks[module.layer_idx, part]
            torch.maximum(peak, tensor[0].abs().amax(1), out=peak)
        return plain(module, query, key, value, *rest, **options)

    modeling.eager_attention_forward = observed
    used = {}
    for path in args.texts:
        ids = tokenizer(path.read_text(errors='ignore')[:12 * args.tokens]).input_ids[:args.tokens]
        model(torch.tensor([ids], device=device), use_cache=False, logits_to_keep=1)
        used[path.name] = dict(tokens=len(ids), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    shifts = shifts_of(peaks.cpu().double().numpy(), (args.key_margin, args.value_margin))
    np.save(args.output, shifts)
    origin = dict(shifts_sha256=hashlib.sha256(shifts.tobytes()).hexdigest(), key_margin=args.key_margin,
                  value_margin=args.value_margin, texts=used, range=[int(shifts.min()), int(shifts.max())])
    args.output.with_suffix('.json').write_text(json.dumps(origin, indent=1) + '\n')
    print(origin['shifts_sha256'], origin['range'], sum(t['tokens'] for t in used.values()), 'tokens')


if __name__ == '__main__':
    main()

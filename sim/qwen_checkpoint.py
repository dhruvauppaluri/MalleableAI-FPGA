"""Local, offline Qwen3 loader and scaled differential fixture. No evaluation data."""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open

from sim.scaled_decoder_fixture import make_fixture


def load_qwen(directory, layers, steps):
    config = json.loads((directory / 'config.json').read_text())
    if (config['model_type'] != 'qwen3' or config['hidden_act'] != 'silu'
            or config.get('attention_bias') or config.get('use_sliding_window')
            or config.get('rope_scaling') or config.get('partial_rotary_factor', 1) != 1
            or not 1 <= layers <= config['num_hidden_layers']):
        raise ValueError('expected dense Qwen3 with full unscaled RoPE')
    spec = dict(d_model=config['hidden_size'], head_dim=config['head_dim'],
                n_heads=config['num_attention_heads'], n_kv_heads=config['num_key_value_heads'],
                n_layers=layers, d_ff=config['intermediate_size'], vocab=config['vocab_size'],
                seq=steps, qk_norm=True, rope_layout='half_split',
                rope_theta=config['rope_theta'], rms_norm_eps=config['rms_norm_eps'],
                tie_word_embeddings=config['tie_word_embeddings'])
    weights = {}
    files = [directory / 'model.safetensors']
    if not files[0].exists():                      # larger models come in several files
        index = json.loads((directory / 'model.safetensors.index.json').read_text())['weight_map']
        files = [directory / name for name in sorted(set(index.values()))]
    for file in files:
        with safe_open(file, framework='pt', device='cpu') as tensors:
            for key in tensors.keys():
                if key.startswith('model.layers.') and int(key.split('.')[2]) >= layers:
                    continue
                weights[key] = tensors.get_tensor(key).float().numpy()
    return spec, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--corrected', action='store_true')
    parser.add_argument('--compact-tied', action='store_true')
    parser.add_argument('--seq-prefetch', action='store_true')
    parser.add_argument('--four', action='store_true')
    parser.add_argument('--stream-bytes', type=int, default=32, choices=(32, 64, 128))
    args = parser.parse_args()
    for filename in ('config.json', 'model.safetensors'):
        with (args.checkpoint / filename).open('rb') as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1 << 20), b''):
                digest.update(chunk)
            print(filename, digest.hexdigest(), flush=True)
    prompt = [151643, 9707, 11, 1879] if args.four else [151643, 9707]
    spec, weights = load_qwen(args.checkpoint, args.layers, len(prompt) + 1)
    spec['seq_prefetch'] = args.seq_prefetch
    spec['compact_tied'] = args.compact_tied
    spec['residual_projection'] = args.corrected
    make_fixture(args.prefix, spec, weights, prompt, 1, stream_bytes=args.stream_bytes, seq_engine=True)


if __name__ == '__main__':
    main()

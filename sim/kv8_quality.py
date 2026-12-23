"""Teacher-forced quality of the byte key and value cache on one document of a split.

A split is a JSON list of {name, ids}. For one document this writes, a position each,
the picked token and the loss of the floating-point model, of the integer reference in one
of its forms. --report compares them.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(logits, target):
    values = np.asarray(logits, dtype=np.float64)
    peak = values.max()
    return int(values.argmax()), float(peak + np.log(np.exp(values - peak).sum()) - values[target])


def report(directory, split):
    modes = [m for m in ('q16', 'kv8', 'plain', 'plain8') if all((directory / f'{m}-{i}.npy').exists() for i in range(len(split)))]
    rows = {mode: [np.load(directory / f'{mode}-{i}.npy') for i in range(len(split))] for mode in ('float', *modes)}
    full = np.concatenate(rows['float'])
    result = dict(documents=len(split), targets=len(full), float_nll=full[:, 1].mean())
    for mode in modes:
        data = np.concatenate(rows[mode])
        same = [float((a[:, 0] == b[:, 0]).mean()) for a, b in zip(rows[mode], rows['float'])]
        result[mode] = dict(next_token_agreement=(data[:, 0] == full[:, 0]).mean(), lowest_document=min(same),
                            nll_degradation=data[:, 1].mean() / full[:, 1].mean() - 1)
    print(json.dumps(result, indent=1, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--index', type=int)
    parser.add_argument('--mode', choices=('float', 'q16', 'kv8', 'plain', 'plain8'),
                        help='plain: no weight correction; 8: byte cache')
    parser.add_argument('--shifts', type=Path)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--targets', type=int, default=1 << 20)
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    if args.report:
        return report(args.directory, split)
    ids = split[args.index]['ids'][: args.targets + 1]
    if args.mode == 'float':
        import torch
        import transformers
        with torch.inference_mode():
            model = transformers.Qwen3ForCausalLM.from_pretrained(
                args.checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation='eager').eval()
            logits = model(torch.tensor([ids[:-1]]), use_cache=False).logits[0].numpy()
        rows = [measure(row, target) for row, target in zip(logits, ids[1:])]
    else:
        from compiler.scaled_integer import Q, ScaledIntegerDecoder
        from sim.native_projection import native_projection
        from sim.qwen_checkpoint import load_qwen
        spec, weights = load_qwen(args.checkpoint, 28, len(ids) - 1)
        spec['residual_projection'] = True
        spec['weight_correction'] = not args.mode.startswith('plain')
        if args.mode in ('kv8', 'plain8'):
            spec['kv_shifts'] = np.load(args.shifts)
        model = ScaledIntegerDecoder(spec, weights)
        del weights
        model.native_projection = native_projection(args.native)
        rows = []
        for token, target in zip(ids[:-1], ids[1:]):
            rows.append(measure(model.step(token)[0] / Q, target))
    np.save(args.directory / f'{args.mode}-{args.index}.npy', np.array(rows))


if __name__ == '__main__':
    main()

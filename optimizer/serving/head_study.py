"""Fit the basis of the two-stage head (ADR-0024) and count the tokens it changes, in exact integers.

  python -m optimizer.serving.head_study fit CHECKPOINT OUT.npy HIDDEN.npz...
  python -m optimizer.serving.head_study check CHECKPOINT BASIS.npy HIDDEN.npz [--positions 20000]

HIDDEN.npz holds `hidden`, the normalized final states of texts, one row a position, as floating point or
Q16 integers. Check on texts
the basis was not fitted to.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compiler.scaled_integer import Q, scaled_rows
from compiler.two_stage_head import GROUP, QUICK, quick_head, spread_order


def load_head(checkpoint):
    from safetensors import safe_open
    with safe_open(Path(checkpoint) / 'model.safetensors', 'pt') as file:
        return file.get_tensor('model.embed_tokens.weight').float().numpy()


def fit(states):
    """The strongest directions of the states: width x 256."""
    total = sum(part.T @ part for part in (np.asarray(part, dtype=np.float32).astype(np.float64) for part in states))
    return np.linalg.eigh(total)[1][:, ::-1][:, :QUICK].astype(np.float32)


def bytes_of(values):
    """Rows of Q16 integers as signed bytes, each with its own step."""
    step = np.maximum(1, (np.abs(values).max(1, keepdims=True) + 126) // 127)
    return np.sign(values) * ((2 * np.abs(values) + step) // (2 * step)), step


def check(head, basis, values, block=256):
    """By the rules of the chip, for rows of Q16 states: the tokens picked, those of the full head, the
    rows listed. Equal results of the full head go to the first token, as argmax does."""
    import torch
    rows, scales = scaled_rows(head)
    quick, transform = quick_head(head, basis)
    transform_rows, transform_scales = scaled_rows(transform)
    order = spread_order(len(head))
    full = torch.from_numpy(rows[order].astype(np.float32))
    small = torch.from_numpy(quick[order].astype(np.float32))
    scale = scales[order].astype(np.float64)
    picked, whole, listed = [], [], []
    for first in range(0, len(values), block):
        value = np.asarray(values[first:first + block], dtype=np.int64)
        exact, step = bytes_of(value)
        # Dot products stay below 2^24, so single precision holds them exactly.
        logits = (torch.from_numpy(exact.astype(np.float32)) @ full.T).double().numpy() * scale * step
        logits = np.rint(logits / (1 << 30))
        reduced = np.rint((exact @ transform_rows.T.astype(np.int64)) * transform_scales * step / (1 << 30)).astype(np.int64)
        scores = (torch.from_numpy(bytes_of(reduced)[0].astype(np.float32)) @ small.T).view(len(value), -1, GROUP)
        best, place = scores.topk(2, 2)
        peak = torch.cummax(best[:, :, 0], 1).values[:, :, None]
        keep = ((4 * best >= peak) | (best == peak)).numpy()
        position = (place + GROUP * torch.arange(place.shape[1])[None, :, None]).numpy()
        for i in range(len(value)):
            mine = position[i][keep[i]]
            picked.append(order[mine[np.argmax(logits[i][mine])]])
            whole.append(order[logits[i] == logits[i].max()].min())
            listed.append(len(mine))
    return np.array(picked), np.array(whole), np.array(listed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('fit', 'check'))
    parser.add_argument('checkpoint')
    parser.add_argument('basis')
    parser.add_argument('hidden', nargs='+')
    parser.add_argument('--positions', type=int, default=20000)
    args = parser.parse_args()
    if args.command == 'fit':
        np.save(args.basis, fit(np.load(name)['hidden'] for name in args.hidden))
        return
    head, basis = load_head(args.checkpoint), np.load(args.basis)
    for name in args.hidden:
        states = np.load(name)['hidden']
        if len(states) > args.positions:
            states = states[np.sort(np.random.default_rng(0).choice(len(states), args.positions, replace=False))]
        picked, whole, listed = check(head, basis, states if states.dtype.kind == 'i' else np.rint(states.astype(np.float64) * Q))
        print(json.dumps(dict(file=Path(name).name, positions=len(states), changed=int((picked != whole).sum()),
                              rows_listed=dict(mean=round(float(listed.mean())), worst=int(listed.max())),
                              head_cycles=len(head) // 4 + 2 * round(float(listed.mean())), full_head_cycles=len(head) + -(-len(head) // 256))))


if __name__ == '__main__':
    main()

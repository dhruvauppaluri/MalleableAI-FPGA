"""Every answer token of card runs against the exact integer model (sim/batched_reference.py), on a Mac.

  python -m tools.f2.check_batched OUT.texts.json... --checkpoint DIR --shifts S.npy --head-basis B.npy --library build/batched.so

The files are those of people_run: for every chat its whole text and the spans of the answers. The model reads the text, and what it picks before
each answer token must be that token. Its cache starts empty for every chat; the card kept its own from turn to turn.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np


def main():
    from sim.batched_reference import BatchedReference, library
    from sim.qwen_checkpoint import load_qwen
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('texts', type=Path, nargs='+')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--shifts', type=Path, required=True)
    parser.add_argument('--head-basis', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--positions', type=int, default=6000, help='positions read at a time')
    args = parser.parse_args()
    spec, weights = load_qwen(args.checkpoint, 28, 4096)
    spec.update(compact_tied=True, residual_projection=True, weight_correction=False, kv_shifts=np.load(args.shifts), head_basis=np.load(args.head_basis))
    model, bad = BatchedReference(spec, weights, library(args.library)), 0
    for path in args.texts:
        chats, checked, wrong, start = json.loads(path.read_text()), 0, 0, time.time()
        left = sorted(chats, key=lambda name: (len(chats[name]['prompt']), name))
        while left:
            part, longest = [], 0
            while left and (not part or (len(part) + 1) * max(longest, len(chats[left[0]]['prompt'])) <= args.positions):
                longest = max(longest, len(chats[left[0]]['prompt']))
                part.append(left.pop(0))
            read = [chats[name]['prompt'][:-1] for name in part]
            model.start(len(part), max(map(len, read)))
            states, at = model.forward(dict(enumerate(read))), 0
            places = []
            for name, text in zip(part, read):
                places += [(at + p - 1, chats[name]['prompt'][p]) for a, b in chats[name]['spans'] for p in range(a, b)]
                at += len(text)
            rows, tokens = map(np.array, zip(*places))
            picked = np.concatenate([model.head(states[rows[i:i + 2048]])[0] for i in range(0, len(rows), 2048)])
            checked, wrong = checked + len(tokens), wrong + int((picked != tokens).sum())
            print(f'{path.name}: {checked} answer tokens, {wrong} wrong, {len(left)} chats left, {time.time() - start:.0f} s', flush=True)
        bad += wrong
    raise SystemExit(bad > 0)


if __name__ == '__main__':
    main()

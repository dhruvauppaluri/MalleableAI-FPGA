"""Tokens a step of an exported pair of guessers on held-out texts that the model wrote itself, in the exact integers of the chip.

  python -m optimizer.serving.exact_own GUESSER.npz ROWS.npz OUT.json --data STEM... --checkpoint DIR --table TABLE.npy [--each 12] [--tokens 160]

Three arms: the networks alone, with copied guesses, and with copies and the word list that follows the text (`full`).
The texts are the held-out ones of stream_train.py, the same number of each kind. The first token of a text is taken as given.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from compiler.copied_guess import CopiedGuess
from compiler.guesser_list import ListRows, follow, relist
from optimizer.serving.exact_users import Late
from optimizer.serving.guesser_export import embedding_of, load, three_lanes

HELD = {}


def texts_of(stems, each, tokens):
    from optimizer.serving.draft_train import is_validation
    found = {}
    for stem in stems:
        at = 0
        for row in json.loads(Path(stem + '.json').read_text()):
            here = found.setdefault(row['task'], [])
            if is_validation(row['source']) and len(row['output']) > 20 and len(here) < each:
                here.append((stem, at, row['task'], row['prompt'], row['output'][:tokens]))
            at += len(row['output'])
    return [text for part in found.values() for text in part]


def start(args):
    embedding = np.load(args.table, mmap_mode='r')
    config = json.loads((args.checkpoint / 'config.json').read_text())
    data = np.load(args.rows)
    HELD.update(table=embedding, guesser=load(args.guesser, round(config['rms_norm_eps'] * (1 << 32))),
                rows=ListRows(embedding, float(data['spread']), [data['first'], data['second']]))


def one(text):
    stem, at, kind, prompt, output = text
    base, begin = HELD['guesser'], len(prompt)
    states = {name: Late(np.load(stem + end, mmap_mode='r')[at:at + len(output)].astype(np.float32), begin) for name, end in (('hidden', '.npy'), ('middle21', '-21.npy'))}
    data = dict(prompt=np.array(prompt + output[:1]), picked=np.array(prompt[1:] + output), **states)
    own = relist(base, follow(base.words, prompt), HELD['rows'])
    made = {}
    for arm, guesser, copied in (('network', base, None), ('copies', base, CopiedGuess(prompt + output[:1])), ('full', own, CopiedGuess(prompt + output[:1]))):
        steps = three_lanes(guesser, data, HELD['table'], copied)
        made[arm] = sum(kept for _, kept, *_ in steps), len(steps)
    return dict(kind=kind, made=made)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('guesser', type=Path)
    parser.add_argument('rows', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data', nargs='+', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--table', type=Path, required=True, help='the embedding as a .npy of 32-bit floats; made when missing')
    parser.add_argument('--each', type=int, default=12)
    parser.add_argument('--tokens', type=int, default=160)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if not args.table.exists():
        np.save(args.table, embedding_of(args.checkpoint).astype(np.float32))
    texts = texts_of(args.data, args.each, args.tokens)
    with ProcessPoolExecutor(args.jobs, initializer=start, initargs=(args,)) as pool:
        rows = list(pool.map(one, texts))
    args.output.write_text(json.dumps(rows))
    for kind in [*sorted({row['kind'] for row in rows}), 'all']:
        part = [row['made'] for row in rows if kind in (row['kind'], 'all')]
        print(f'{kind:12} {len(part):4} texts', *(f'{arm} {sum(m[arm][0] for m in part) / sum(m[arm][1] for m in part):.3f}' for arm in ('network', 'copies', 'full')), flush=True)


if __name__ == '__main__':
    main()

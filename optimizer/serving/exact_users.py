"""Users' requests by the card's exact integers, each with its own word list, and what changing the list costs.

  python -m optimizer.serving.exact_users OUT.json --users STEM --checkpoint DIR --today GUESSER.npz FIRST.pt SECOND.pt
      --new GUESSER.npz PAIR.pt [--native LIB] [--jobs 4] [--limit N] [--part dev] [--same-list]

The guesser and the choice of steps are exact (compiler/guesser.py, guesser_export.three_lanes); the model's states are those
of states.py, in floating point, which gives the card's totals within 0.2% (LOG.md, E1). Arms: today (deployed list), list
(deployed guessers, following list), new (new guessers, following list; with --same-list the deployed one).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from compiler.copied_guess import CopiedGuess, StepRule
from compiler.guesser_list import ListRows, relist
from optimizer.serving.guesser_export import load, three_lanes
from optimizer.serving.user_memory import RECENT, Users, follow, over

HELD = {}


class Late:
    """States of the answer, found by their position in the whole text."""

    def __init__(self, values, start):
        self.values, self.start = values, start

    def __getitem__(self, position):
        value = np.asarray(self.values[position - self.start], dtype=np.float64)
        return np.rint(value * 65536).clip(-2**31, 2**31 - 1).astype(np.int32)


def outs(first, second):
    import torch
    first = torch.load(first, weights_only=True)
    pair = first if second is None else torch.load(second, weights_only=True)
    return [first['state']['out.weight'].double().numpy(), pair['second' if 'second' in pair else 'state']['out.weight'].double().numpy()]


def start(args):
    config = json.loads((args.checkpoint / 'config.json').read_text())
    table = np.load(args.table, mmap_mode='r')
    epsilon, guessers = round(config['rms_norm_eps'] * (1 << 32)), {}
    for name, path, parts in (('today', args.today[0], args.today[1:]), ('new', args.new[0], (args.new[1], None))):
        guesser = load(path, epsilon)
        if args.native:
            from sim.native_projection import native_projection
            guesser.native_projection = native_projection(args.native)
        guessers[name] = guesser, ListRows(table, args.spread, outs(*parts))
    HELD.update(args=args, table=table, guessers=guessers, data=Users([args.users], part=args.part))


def one(number):
    args, table, data = HELD['args'], HELD['table'], HELD['data']
    found, recent, last = [], [], {}
    for i in data.users[number]:
        text = data.texts[i]
        h, m = data.states(i)
        begin = len(text.prompt) - 1
        states = dict(prompt=np.array(text.prompt), picked=np.array(text.prompt[1:] + text.output), hidden=Late(h, begin), middle21=Late(m, begin))
        for arm in ('today', 'list', 'new', 'rule'):
            if args.same_list and arm == 'list' or arm == 'rule' and not args.rule:
                continue
            base, rows = HELD['guessers']['new' if arm in ('new', 'rule') else 'today']
            clock, guesser, changed = time.perf_counter(), base, 0
            if arm != 'today' and not args.same_list:
                words = follow(base.words, text.prompt + recent)
                guesser = relist(base, words, rows)
                changed = sum(a != b for a, b in zip(last.get(arm, base.words), words))
                last[arm] = words
            clock = time.perf_counter() - clock
            steps = three_lanes(guesser, states, table, CopiedGuess(text.prompt), StepRule.load(args.rule, base.lead) if arm == 'rule' else None)
            found.append((arm, dict(user=number, place=data.rows[i].get('place', 0), main=data.rows[i].get('main'), kind=data.rows[i].get('kind'),
                                    tokens=sum(kept for _, kept, *_ in steps), steps=len(steps), changed=changed, seconds=clock)))
        recent = list(dict.fromkeys(text.output[::-1] + text.prompt[::-1] + recent))[:RECENT]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('--users', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--table', type=Path, required=True, help='the embedding as a .npy of 32-bit floats; made when missing')
    parser.add_argument('--today', type=Path, nargs=3, required=True)
    parser.add_argument('--new', type=Path, nargs=2, required=True)
    parser.add_argument('--rule', type=Path, help='also score the new guessers with this table of steps (live/choice.py)')
    parser.add_argument('--native', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--part')
    parser.add_argument('--same-list', action='store_true')
    args = parser.parse_args()
    if not args.table.exists():
        from optimizer.serving.guesser_export import embedding_of
        np.save(args.table, embedding_of(args.checkpoint).astype(np.float32))
    args.spread = float(np.load(args.table, mmap_mode='r').std(ddof=1))
    results = {}
    count = len(Users([args.users], part=args.part).users[:args.limit])
    with ProcessPoolExecutor(args.jobs, initializer=start, initargs=(args,)) as pool:
        for number, rows in enumerate(pool.map(one, range(count))):
            for arm, row in rows:
                results.setdefault(arm, []).append(row)
            print('user', number + 1, 'of', count, flush=True)
    args.out.write_text(json.dumps(results))
    say = lambda c: '%+.2f%% [%+.2f, %+.2f] worst user %+.1f%%' % tuple(100 * (x - 1) for x in (c['ratio'], c['low'], c['high'], min(c['users'])))
    for arm, rows in results.items():
        line = f"{arm:6} {sum(r['tokens'] for r in rows) / sum(r['steps'] for r in rows):.3f}"
        if arm != 'today':
            changed, seconds = (np.array([r[k] for r in rows]) for k in ('changed', 'seconds'))
            line += f' | {say(over(results, arm, "today"))} | places changed: median {np.median(changed):.0f}, most {changed.max()}; list ready in {1000 * np.median(seconds):.0f} ms, most {1000 * seconds.max():.0f}'
        print(line)


if __name__ == '__main__':
    main()

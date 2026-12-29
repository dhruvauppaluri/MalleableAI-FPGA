"""Speed over people's sessions on the card (day_run), all requests, right after a change of subject, and by kind.

  python -m tools.f2.day_table OUT.json...

A request with several runs counts with its mean. Speed is tokens made over decoding time; intervals: bootstrap over requests.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

CLOCK_HZ = 250e6


def main():
    held = defaultdict(lambda: defaultdict(list))
    for path in map(Path, sys.argv[1:]):
        for row in json.loads(path.read_text()):
            held[row['name']][row['arm']].append(row)
    names, draw = sorted(held), np.random.default_rng(0)
    arms = sorted({arm for name in names for arm in held[name]}, key='today new rule'.split().index)
    sums = {arm: np.array([[held[n][arm][0]['made'], held[n][arm][0]['steps'], np.mean([r['cycles'] for r in held[n][arm]])] for n in names]) for arm in arms}
    kinds, switched = np.array([held[n]['today'][0]['kind'] for n in names]), np.array([bool(held[n]['today'][0]['switched']) for n in names])

    def speed(arm, pick):
        return sums[arm][pick, 0].sum() / sums[arm][pick, 2].sum() * CLOCK_HZ

    def say(title, mask):
        pick = np.flatnonzero(mask)
        line = f'{title:28} {len(pick):3} requests  today {speed("today", pick):6.1f}'
        boot = [draw.choice(pick, len(pick)) for _ in range(4000)]
        for arm in arms[1:]:
            low, high = np.percentile([speed(arm, b) / speed('today', b) - 1 for b in boot], (2.5, 97.5)) * 100
            line += f' | {arm} {speed(arm, pick):6.1f} {100 * (speed(arm, pick) / speed("today", pick) - 1):+.1f}% [{low:+.1f}, {high:+.1f}]'
        print(line)
    say('all', np.ones(len(names), bool))
    say('right after a change', switched)
    say('same subject as before', ~switched)
    for kind in sorted(set(kinds)):
        say(kind, kinds == kind)
    print('steps', {arm: int(sums[arm][:, 1].sum()) for arm in arms}, 'tokens', int(sums['today'][:, 0].sum()))
    for person in sorted({n[:4] for n in names}):
        say(person, np.array([n.startswith(person) for n in names]))
    spread = [np.ptp([r['cycles'] for r in held[n][arm]]) / np.mean([r['cycles'] for r in held[n][arm]]) for n in names for arm in arms if len(held[n][arm]) > 1]
    if spread:
        print(f'two runs of the same request differ by {100 * np.median(spread):.2f}% (median), {100 * max(spread):.2f}% at most')
    lists = [r for n in names for r in held[n].get('new', []) if 'write_ms' in r]
    if lists:
        print('list, medians:', ', '.join(f'{k} {np.median([r[k] for r in lists]):.2f}' for k in ('places', 'bytes', 'choose_ms', 'write_ms')),
              f"| first token {np.median([r['first_ms'] for r in lists]):.0f} ms")


if __name__ == '__main__':
    main()

"""The questions of the manifest ("Eighteen fresh people") from the runs of people_run.py.   people_table.py NEW.json TODAY.json [NEXT.json]

Tokens/s are sums of tokens over sums of cycles; intervals: bootstrap over people. NEXT is another run with better guessers, if any.
"""
import json
import sys

import numpy as np

CLOCK = 250e6
DRAWS = np.random.default_rng(1).integers(0, 18, (10000, 18))


def table(rows, pick=lambda r: True):
    """[made, cycles] of every person."""
    people = sorted({r['person'] for r in rows})
    return np.array([[sum(r[k] for r in rows if r['person'] == p and pick(r)) for k in ('made', 'cycles')] for p in people], float)


def rate(t):
    return t[..., 0].sum(-1) * CLOCK / t[..., 1].sum(-1)


def over(a, b):
    """Gain of a over b in percent, with its interval, and the lowest person."""
    draws = DRAWS % len(a)
    each = rate(a[draws]) / rate(b[draws])
    low, high = np.quantile(each, [.025, .975])
    person = (a[:, 0] / a[:, 1]) / (b[:, 0] / b[:, 1])
    return f'{100 * (rate(a) / rate(b) - 1):+.1f}% [{100 * (low - 1):+.1f}, {100 * (high - 1):+.1f}], lowest person {100 * (person.min() - 1):+.1f}%'


def words(rows, texts, deployed, arm):
    """Of the answers' tokens that the deployed list lacks and a step tried to guess: how many it had, by how often the person had met them."""
    tried, right, recent = np.zeros(4), np.zeros(4), {}
    for r in rows:
        if r['arm'] != arm:
            continue
        text, (first, stop) = texts[f"{r['person']}-{r['chat']}"]['prompt'], texts[f"{r['person']}-{r['chat']}"]['spans'][r['turn']]
        met = recent.setdefault(r['person'], {}) if r['chat'] or r['turn'] else recent.__setitem__(r['person'], {}) or recent[r['person']]
        start = texts[f"{r['person']}-{r['chat']}"]['spans'][r['turn'] - 1][1] if r['turn'] else 0
        for t in text[start:first + 1]:
            met[t] = met.get(t, 0) + 1
        at = first + 1
        for kept, *_ in r['kinds']:
            if at >= stop:
                break
            token = text[at]
            if token not in deployed:
                place = min(met.get(token, 0), 3)
                tried[place] += 1
                right[place] += kept > 1
            for t in text[at:min(at + kept, stop)]:
                met[t] = met.get(t, 0) + 1
            at += kept
    return tried, right


def main():
    new, today = (json.load(open(p)) for p in sys.argv[1:3])
    deployed = set(json.load(open(sys.argv[3]))) if len(sys.argv) > 3 else None
    arms = {}
    for name, runs in (('', new['runs']), ('old ', today['runs'])):
        for r in runs:
            arms.setdefault(name + r['arm'], []).append(r)
    print('| Arm | Tokens/s | Tokens a step | Over no guesses | ')
    for name, rows in sorted(arms.items(), key=lambda x: rate(table(x[1]))):
        print(f"| {name} | {rate(table(rows)):.1f} | {sum(r['made'] for r in rows) / sum(r['steps'] for r in rows):.3f} | {rate(table(rows)) / rate(table(arms['plain'])):.2f}x |")
    t = {name: table(rows) for name, rows in arms.items()}
    for question, a, b in (('P2 full over yesterday', 'full', 'old copies'), ('   new guessers', 'copies', 'old copies'), ('   live list', 'list', 'copies'), ('   table of steps', 'full', 'list'),
                           ('   copies', 'full', 'full-copies'), ('P3 own list over a stranger\'s', 'full', 'stranger'), ('P3 own list over the fixed one', 'full', 'full-list'),
                           ('   a stranger\'s list over the fixed one', 'stranger', 'full-list'), ('P6 with the past over the prompt alone', 'full', 'prompt')):
        print(f'{question:42} {over(t[a], t[b])}')
    for turn in range(4):
        pick = lambda r: r['turn'] == turn
        print(f"P5 turn {turn + 1}: full {rate(table(arms['full'], pick)):.0f} tokens/s, over the guessers alone {over(table(arms['full'], pick), table(arms['network'], pick))}; "
              f"over yesterday {over(table(arms['full'], pick), table(arms['old copies'], pick))}")
    late = [table(arms[a], lambda r: r['turn'] >= 2) for a in ('full', 'network')]
    early = [table(arms[a], lambda r: r['turn'] == 0) for a in ('full', 'network')]
    ratio = lambda x: rate(x[0]) / rate(x[1])
    boot = np.array([ratio([x[d] for x in late]) / ratio([x[d] for x in early]) for d in DRAWS])
    print(f'P5 later turns against the first: {100 * (ratio(late) / ratio(early) - 1):+.1f}% [{100 * (np.quantile(boot, .025) - 1):+.1f}, {100 * (np.quantile(boot, .975) - 1):+.1f}]')
    for chat in range(4):
        pick = lambda r: r['chat'] == chat
        print(f"P7 chat {chat + 1}: full {rate(table(arms['full'], pick)):.0f} tokens/s; over the fixed list {over(table(arms['full'], pick), table(arms['full-list'], pick))}; "
              f"over yesterday {over(table(arms['full'], pick), table(arms['old copies'], pick))}")
    first = [r['first_ms'] for r in arms['full'] if r['turn']]
    print(f"first token of later turns {np.median(first):.0f} ms (median), {max(first):.0f} at most; changed places {np.median([r['changed'] for r in arms['full']]):.0f}; "
          f"whole turn {np.median([r['wall_ms'] for r in arms['full']]):.0f} ms, without guesses {np.median([r['wall_ms'] for r in arms['plain']]):.0f} ms (medians)")
    if deployed:
        for arm in ('network', 'full-copies', 'copies', 'full'):
            tried, right = words(new['runs'], new['texts'], deployed, arm)
            print(f'P4 {arm:12} words the deployed list lacks, met before 0, 1, 2, 3+ times: ' + ', '.join(f'{int(r)}/{int(n)} ({100 * r / max(n, 1):.0f}%)' for r, n in zip(right, tried)))


if __name__ == '__main__':
    main()

"""The tables of a `people_run`: the median run of every turn, rates as tokens over time, gains with intervals over the people (or threads).

  python -m tools.f2.people_table RUNS.json [--against plain] [--pairs full:network,full:stranger] [--subjects]
"""
import argparse
import gzip
import json
from pathlib import Path
import random

CLOCK_HZ = 250_000_000


def medians(rows):
    """{arm: {person: [median run of each turn]}}; the lower middle one if the number of runs is even. All runs of a turn must have made the same tokens' worth of answer."""
    turns = {}
    for row in rows:
        turns.setdefault((row['arm'], row['person'], row['chat'], row['turn']), []).append(row)
    out = {}
    for (arm, person, _, _), runs in sorted(turns.items()):
        runs.sort(key=lambda r: r['cycles'] / r['made'])
        out.setdefault(arm, {}).setdefault(person, []).append(runs[(len(runs) - 1) // 2])
    return out


def rate(rows):
    return CLOCK_HZ * sum(r['made'] for r in rows) / sum(r['cycles'] for r in rows)


def gain(one, other, people, draws=10_000, seed=1):
    """(ratio of the rates, low, high): the people are drawn again with replacement, both arms with the same people."""
    sums = [[(sum(r['made'] for r in arm[p]), sum(r['cycles'] for r in arm[p])) for p in people] for arm in (one, other)]

    def ratio(picked):
        rates = [sum(side[i][0] for i in picked) / sum(side[i][1] for i in picked) for side in sums]
        return rates[0] / rates[1]
    draw, n = random.Random(seed), len(people)
    drawn = sorted(ratio(draw.choices(range(n), k=n)) for _ in range(draws))
    return ratio(range(n)), drawn[int(.025 * draws)], drawn[int(.975 * draws) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--against', default='plain')
    parser.add_argument('--pairs', default='')
    parser.add_argument('--subjects', action='store_true')
    args = parser.parse_args()
    with (gzip.open if args.runs.suffix == '.gz' else open)(args.runs, 'rt') as file:
        rows = json.load(file)['runs']
    arms = medians(rows)
    people = sorted(set.intersection(*(set(a) for a in arms.values())))
    print(f"{len(people)} people or threads, {len(rows)} runs")
    for arm, by in arms.items():
        every = [r for p in people for r in by[p]]
        line = f"{arm:12} {rate(every):6.1f} tokens/s  {sum(r['made'] for r in every) / sum(r['steps'] for r in every):.3f} a step"
        if args.against in arms and arm != args.against:
            line += '  {:.3f}x [{:.3f}, {:.3f}]'.format(*gain(by, arms[args.against], people))
        print(line)
    for pair in filter(None, args.pairs.split(',')):
        one, other = pair.split(':')
        print('{} over {}: {:+.2f}% [{:+.2f}, {:+.2f}]'.format(one, other, *(100 * (x - 1) for x in gain(arms[one], arms[other], people))))
    if args.subjects:
        for subject in sorted({r['subject'] for r in rows}):
            rates = {arm: [r for p in people for r in by[p] if r['subject'] == subject] for arm, by in arms.items()}
            print(f"{subject:10} {len(next(iter(rates.values())))} turns  " + '  '.join(f'{arm} {rate(of):.1f}' for arm, of in rates.items() if of))


if __name__ == '__main__':
    main()

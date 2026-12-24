"""Choose when to use each guesser on validation text, then score other text once.

  choose  --dir DIR [--costs card.json] [--host MS]                 settings, from validation-*.npz
  score   --dir DIR [--costs card.json] [--host MS] --name final    those settings on NAME-*.npz

A step of the card with n tokens of context takes single0 + single1 * n ms, and a step that
also carries a guess pair0 + pair1 * n. A right guess saves the next step. So a guess pays
when it is right more often than pair / single - 1, which rises with the context: a policy
proposes the model's token when its confidence is above that by a margin, or else a copied
one when the match is long enough. `--host` is the time of the guesser itself, once a step.
"""
import argparse
import json
from pathlib import Path

import numpy as np

# Measured on the card (docs/v2/evidence/f2-wide-20261223), fitted to 348 steps.
CARD = dict(single0=5.671, single1=0.01973, pair0=8.870, pair1=0.03946)
MATCHES = (2, 3, 4, 5, 6, 8, 12, 16, 24, 99)
MARGINS = (*np.round(np.arange(-0.2, 0.36, 0.02), 2), 9.0)


def load(path):
    z = np.load(path)
    at = np.r_[0, np.cumsum(z['length'])]
    return [(z['values'][at[i]:at[i + 1]], int(z['prompt'][i])) for i in range(len(at) - 1)], z['task'], z['source']


def spent(texts, margin, match, cost, host=0.0):
    """Tokens and milliseconds of every text under one policy."""
    out = np.zeros((len(texts), 2))
    for i, (v, prompt) in enumerate(texts):
        n = len(v)
        context = prompt + np.arange(n)
        single = cost['single0'] + cost['single1'] * context + host
        pair = cost['pair0'] + cost['pair1'] * context + host
        own = v[:, 1] >= pair / single - 1 + margin
        ask = own | (v[:, 3] >= match)
        skip = (ask & (np.where(own, v[:, 0], v[:, 2]) > 0)).tolist()
        time, t, step = 0.0, 0, np.where(ask, pair, single).tolist()
        while t < n:
            time += step[t]
            t += 2 if skip[t] else 1
        out[i] = n, time
    return out


def speed(s):
    return 1000 * s[:, 0].sum() / s[:, 1].sum()


def interval(a, b, source, draws=4000):
    """Relative gain of a over b with a 95% interval; whole sources are resampled."""
    groups = [np.flatnonzero(source == s) for s in sorted(set(source))]
    sa, sb = (np.array([x[g].sum(0) for g in groups]) for x in (a, b))
    pick = np.random.default_rng(0).integers(0, len(groups), (draws, len(groups)))
    ratio = (sa[pick, 0].sum(1) / sa[pick, 1].sum(1)) / (sb[pick, 0].sum(1) / sb[pick, 1].sum(1)) - 1
    return speed(a) / speed(b) - 1, *np.quantile(ratio, (0.025, 0.975))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('choose', 'score'))
    parser.add_argument('--dir', type=Path, required=True)
    parser.add_argument('--costs', type=Path)
    parser.add_argument('--host', type=float, default=0.0)
    parser.add_argument('--name', default='final')
    args = parser.parse_args()
    cost = json.loads(args.costs.read_text()) if args.costs else CARD
    chosen_path = args.dir / 'chosen.json'
    if args.mode == 'choose':
        chosen = {}
        for path in sorted(args.dir.glob('validation-*.npz')):
            texts, _, _ = load(path)
            plain = speed(spent(texts, 9.0, 99, cost))
            for policy, margins, matches in (('copy', (9.0,), MATCHES), ('model', MARGINS, (99,)), ('both', MARGINS, MATCHES)):
                best = max((speed(spent(texts, h, m, cost, 0 if policy == 'copy' else args.host)), -abs(h), m, h) for h in margins for m in matches)
                chosen[f"{path.stem.removeprefix('validation-')} {policy}"] = dict(speed=best[0] / plain, margin=float(best[3]), match=int(best[2]))
        chosen_path.write_text(json.dumps(dict(cost=cost, host=args.host, policies=chosen), indent=1) + '\n')
        print(f'no guesses: {plain:.1f} tokens/s')
        for name, c in chosen.items():
            print(f"{name:16s} {c['speed']:.4f}  margin {c['margin']:+.2f}, match >= {c['match']}")
        return
    chosen, runs = json.loads(chosen_path.read_text()), {}
    if chosen['cost'] != cost or chosen['host'] != args.host:
        parser.error('the settings were chosen for other costs')
    for name, c in chosen['policies'].items():
        model, policy = name.split()
        texts, task, source = load(args.dir / f'{args.name}-{model}.npz')
        if not runs:
            runs['none'] = spent(texts, 9.0, 99, cost)
            print(f"no guesses: {speed(runs['none']):.1f} tokens/s, {len(texts)} texts, {int(runs['none'][:, 0].sum())} tokens")
        runs[name] = spent(texts, c['margin'], c['match'], cost, 0 if policy == 'copy' else args.host)
        by = {t: round(speed(runs[name][task == t]) / speed(runs['none'][task == t]), 3) for t in sorted(set(task))}
        print('%-16s %6.1f tokens/s, %+.2f%% [%+.2f, %+.2f] over none' % (name, speed(runs[name]), *(100 * x for x in interval(runs[name], runs['none'], source))), by)
    base = next(v for k, v in runs.items() if k.endswith('copy'))
    for policy in ('model', 'both'):
        kinds = sorted({k.split('-')[0] for k in runs if k.endswith(policy)})
        mean = {k: np.mean([v for n, v in runs.items() if n.startswith(k + '-') and n.endswith(policy)], 0) for k in kinds}
        for k in kinds:
            print('%-5s (%s) over copying alone %+.2f%% [%+.2f, %+.2f]' % (k, policy, *(100 * x for x in interval(mean[k], base, source))))
            if k != 'ssm' and 'ssm' in mean:
                print('ssm over %-5s (%s) %+.2f%% [%+.2f, %+.2f]' % (k, policy, *(100 * x for x in interval(mean['ssm'], mean[k], source))))


if __name__ == '__main__':
    main()

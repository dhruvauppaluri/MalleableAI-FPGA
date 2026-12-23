"""Choose when to use each guesser on validation text, then score other text once.

  choose  --dir DIR --cost 1.63                 settings per guesser, from validation-*.npz
  score   --dir DIR --cost 1.63 --name final    the chosen settings on NAME-*.npz

A turn that carries a guess costs `--cost` plain turns and yields two tokens when the guess
is right. Speed is tokens per plain-turn time, so 1.0 is no guessing. A policy may propose
the model's token when its confidence passes a threshold, or else a copied one when the
match is long enough. `--host` adds that many plain turns for every step the guesser runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

MATCHES = (2, 3, 4, 5, 6, 8, 12, 16, 24, 99)


def load(path):
    z = np.load(path)
    at = np.r_[0, np.cumsum(z['length'])]
    return [z['values'][at[i]:at[i + 1]] for i in range(len(at) - 1)], z['task'], z['source']


def spent(texts, threshold, match, cost, host=0.0):
    """Tokens and turn time of every text under one policy."""
    out = np.zeros((len(texts), 2))
    for i, v in enumerate(texts):
        own = v[:, 1] >= threshold
        ask = own | (v[:, 3] >= match)
        skip = ask & (np.where(own, v[:, 0], v[:, 2]) > 0)
        t, time, n = 0, 0.0, len(v)
        while t < n:
            time += cost if ask[t] else 1.0
            t += 2 if skip[t] else 1
        out[i] = n, time + host * n
    return out


def speed(s):
    return s[:, 0].sum() / s[:, 1].sum()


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
    parser.add_argument('--cost', type=float, required=True)
    parser.add_argument('--host', type=float, default=0.0)
    parser.add_argument('--name', default='final')
    args = parser.parse_args()
    chosen_path = args.dir / 'chosen.json'
    if args.mode == 'choose':
        chosen = {}
        for path in sorted(args.dir.glob('validation-*.npz')):
            texts, _, _ = load(path)
            levels = np.r_[np.unique(np.quantile(np.concatenate(texts)[:, 1], np.linspace(0.3, 0.995, 60))), 2.0]
            for policy, thresholds, matches in (('copy', (2.0,), MATCHES), ('model', levels, (99,)), ('both', levels, MATCHES)):
                best = max((speed(spent(texts, h, m, args.cost, 0 if policy == 'copy' else args.host)), h, m) for h in thresholds for m in matches)
                chosen[f"{path.stem.removeprefix('validation-')} {policy}"] = dict(speed=best[0], threshold=float(best[1]), match=int(best[2]))
        chosen_path.write_text(json.dumps(dict(cost=args.cost, host=args.host, policies=chosen), indent=1) + '\n')
        for name, c in chosen.items():
            print(f"{name:16s} {c['speed']:.4f}  confidence >= {c['threshold']:.3f}, match >= {c['match']}")
        return
    chosen, runs = json.loads(chosen_path.read_text()), {}
    if chosen['cost'] != args.cost or chosen['host'] != args.host:
        parser.error('the settings were chosen for another cost')
    for name, c in chosen['policies'].items():
        model, policy = name.split()
        texts, task, source = load(args.dir / f'{args.name}-{model}.npz')
        runs[name] = spent(texts, c['threshold'], c['match'], args.cost, 0 if policy == 'copy' else args.host)
        by = {t: round(speed(runs[name][task == t]), 3) for t in sorted(set(task))}
        print(f'{name:16s} {speed(runs[name]):.4f}', by)
    base = next(v for k, v in runs.items() if k.endswith('copy'))
    for name, r in runs.items():
        if not name.endswith('copy'):
            print('%-16s over copying alone %+.2f%% [%+.2f, %+.2f]' % (name, *(100 * x for x in interval(r, base, source))))
    for policy in ('model', 'both'):
        kinds = sorted({k.split('-')[0] for k in runs if k.endswith(policy)})
        mean = {k: np.mean([v for n, v in runs.items() if n.startswith(k + '-') and n.endswith(policy)], 0) for k in kinds}
        for k in kinds:
            if k != 'ssm' and 'ssm' in mean:
                print('ssm over %-5s (%s) %+.2f%% [%+.2f, %+.2f]' % (k, policy, *(100 * x for x in interval(mean['ssm'], mean[k], source))))


if __name__ == '__main__':
    main()

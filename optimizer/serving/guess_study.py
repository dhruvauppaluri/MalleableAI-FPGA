"""Learned choices of when to guess the next token, against rules, on held-out text.

  python -m optimizer.serving.guess_study TEXTS.json OUTPUT.json [--cost 1.63] [--seeds 5]

TEXTS holds greedy output of the real model. Texts are split by source, so no prompt
material is shared between training, validation and held-out. Every model estimates the
chance that the present guess is right from the same inputs; it guesses when the estimate
passes a threshold tuned on training text, as for the rules. Speed is relative to never
guessing.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json

import numpy as np

from optimizer.serving.guess import INPUTS, elapsed, features, guesses, hindsight, run_length, running_average

KINDS = ('linear', 'mlp', 'gru', 'ssm', 'selective')
THRESHOLDS = np.round(np.arange(0.2, 0.96, 0.05), 2)


def split_of(source):
    bucket = hashlib.sha256(source.encode()).digest()[0] % 10
    return 'train' if bucket < 5 else 'validation' if bucket < 7 else 'held-out'


def network(kind, states):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            width = INPUTS + (states if kind in ('gru', 'ssm', 'selective') else 0)
            self.out = nn.Linear(width, 1) if kind == 'linear' else nn.Sequential(
                nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 1))
            if kind == 'gru':
                self.memory = nn.GRU(INPUTS, states, batch_first=True)
            if kind in ('ssm', 'selective'):
                self.input = nn.Linear(INPUTS, states, bias=False)
                self.pole = nn.Parameter(torch.linspace(0.0, 4.0, states))     # 2 to 55 turns
            if kind == 'selective':
                self.decay = nn.Linear(INPUTS, states, bias=False)            # the input moves the pole

        def forward(self, x):
            if kind == 'gru':
                x = torch.cat((x, self.memory(x)[0]), -1)
            if kind in ('ssm', 'selective'):
                a, u, h, hs = torch.sigmoid(self.pole + (self.decay(x) if kind == 'selective' else 0 * x[..., :1])), self.input(x), 0, []
                for t in range(x.shape[1]):
                    h = a[:, t] * h + (1 - a[:, t]) * u[:, t]
                    hs.append(h)
                x = torch.cat((x, torch.stack(hs, 1)), -1)
            return self.out(x)[..., 0]
    return Net()


def fit(job):
    """Train on the chance of a right guess; returns that chance for every text."""
    import torch
    kind, seed, texts, states, steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    longest = max(len(r) for _, r in texts)
    x = torch.zeros(len(texts), longest, INPUTS)
    y, mask = torch.zeros(len(texts), longest), torch.zeros(len(texts), longest)
    for i, (_, r) in enumerate(texts):
        x[i, :len(r)], y[i, :len(r)], mask[i, :len(r)] = torch.tensor(features(r)), torch.tensor(r[:, 0]).float(), 1
    part = {s: [i for i, (k, _) in enumerate(texts) if k == s] for s in ('train', 'validation')}
    net, g = network(kind, states), np.random.default_rng(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-3)

    def loss(rows):
        every = torch.nn.functional.binary_cross_entropy_with_logits(net(x[rows]), y[rows], reduction='none')
        return (every * mask[rows]).sum() / mask[rows].sum()
    best, kept = np.inf, None
    for step in range(steps):
        optimizer.zero_grad()
        loss(g.choice(part['train'], min(16, len(part['train'])), replace=False)).backward()
        optimizer.step()
        if step % 25 == 24:
            with torch.no_grad():
                value = float(loss(part['validation']))
            if value < best:
                best, kept = value, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(kept)
    with torch.no_grad():
        p = torch.sigmoid(net(x)).numpy()
    return kind, seed, best, [p[i, :len(r)] for i, (_, r) in enumerate(texts)], sum(v.numel() for v in net.parameters())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('texts')
    parser.add_argument('output')
    parser.add_argument('--cost', type=float, default=1.63, help='a turn with a guess, over a turn without')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--states', type=int, default=16)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--evaluate', default='held-out', choices=('validation', 'held-out'), help='validation while developing')
    args = parser.parse_args()
    raw = [r for r in json.load(open(args.texts)) if len(r['output']) >= 16]
    texts = [(split_of(r['source']), guesses(r['prompt'], r['output'])) for r in raw]
    where = {s: [i for i, (k, _) in enumerate(texts) if k == s] for s in ('train', 'validation', 'held-out')}
    print({s: (len(v), sum(len(texts[i][1]) for i in v)) for s, v in where.items()}, '(texts, turns)')
    hits, c = [r[:, 0] for _, r in texts], args.cost

    def speed(use, part):
        return sum(len(hits[i]) for i in part) / sum(elapsed(hits[i], use[i], c) for i in part)

    def tuned(candidates):
        """The candidate that is fastest on training text."""
        return max(candidates, key=lambda use: speed(use[1], where['train']))
    policies = {'never': ('', [np.zeros(len(h), bool) for h in hits]), 'always': ('', [np.ones(len(h), bool) for h in hits]),
                'match length': tuned([(k, [r[:, 1] >= k for _, r in texts]) for k in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)]),
                'right in a row': tuned([(k, [run_length(h) >= k for h in hits]) for k in range(1, 13)]),
                'row or match': tuned([((k, m), [(run_length(h) >= k) | (r[:, 1] >= m) for h, (_, r) in zip(hits, texts)])
                                       for k in range(1, 9) for m in (4, 6, 8, 12, 16, 32)])}
    averages = {d: [running_average(h, d, 0.3) for h in hits] for d in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
    policies['running average'] = tuned([((d, t), [a > t for a in averages[d]]) for d in averages for t in THRESHOLDS])
    policies['average and match'] = tuned([((d, t, k), [(a > t) & (r[:, 1] >= k) for a, (_, r) in zip(averages[d], texts)])
                                           for d in averages for t in THRESHOLDS for k in (2, 3, 4, 6, 8, 12)])
    with ProcessPoolExecutor(args.workers) as pool:
        fits = list(pool.map(fit, [(k, s, texts, args.states, args.steps) for k in KINDS for s in range(args.seeds)]))
    for kind, seed, _, p, _ in fits:
        policies[f'{kind} {seed}'] = tuned([(t, [q > t for q in p]) for t in THRESHOLDS])

    held, g, report = where[args.evaluate], np.random.default_rng(0), {}
    draws = [g.choice(held, len(held)) for _ in range(1000)]              # texts, resampled
    groups = {n: [n] for n in policies if n.split(' ')[0] not in KINDS} | {k: [f'{k} {s}' for s in range(args.seeds)] for k in KINDS}
    n = np.array([len(h) for h in hits])
    time = {name: np.array([elapsed(h, u, c) for h, u in zip(hits, use)]) for name, (_, use) in policies.items()}
    time['hindsight'] = np.array([hindsight(h, c) for h in hits])
    groups['hindsight'] = ['hindsight']
    base = {}
    for name, members in groups.items():
        value = lambda part: np.mean([n[part].sum() / time[m][part].sum() for m in members])
        base[name] = np.array([value(d) for d in draws])
        low, high = np.percentile(base[name], [2.5, 97.5])
        report[name] = {'speed': value(held), 'interval': [low, high], 'seeds': [n[held].sum() / time[m][held].sum() for m in members],
                        'chosen': [str(policies[m][0]) for m in members if m in policies]}
        print(f'{name:18s} {value(held):.4f} [{low:.4f}, {high:.4f}]', report[name]['chosen'])
    for a, b in [(a, b) for a in ('ssm', 'selective') for b in ('match length', 'right in a row', 'row or match', 'average and match', 'linear', 'mlp', 'gru')]:
        gap = 100 * (base[a] / base[b] - 1)
        report[f'{a} over {b}'] = [gap.mean(), *np.percentile(gap, [2.5, 97.5])]
        print(f'{a} over {b}: {gap.mean():+.2f}% [{np.percentile(gap, 2.5):+.2f}, {np.percentile(gap, 97.5):+.2f}]')
    print('parameters', {k: p for k, _, _, _, p in fits}, 'validation loss', {k: round(float(np.mean([v for q, _, v, _, _ in fits if q == k])), 4) for k in KINDS})
    json.dump({'cost': c, 'evaluated_on': args.evaluate, 'texts': {s: len(v) for s, v in where.items()}, 'policies': report}, open(args.output, 'w'))


if __name__ == '__main__':
    main()

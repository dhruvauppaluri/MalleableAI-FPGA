"""Learned schedulers against fixed settings and queue rules, on traffic they never saw.

  python -m optimizer.serving.study OUTPUT.json [--costs COSTS.json] [--seeds 5]

Every policy sees the same inputs once per epoch and picks one of SETTINGS, where -k is
the queue rule with threshold k. Models learn the price of each setting relative to the
cheapest one, measured by simulating every setting from states the training traces visit.
Rules are tuned on the training traces, models stop on the validation traces, and the
held-out traces are played once at the end.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np

from optimizer.serving import queue as Q

SETTINGS = (0, 1, 2, 3, -2, -3, -4, -6, -8, -12)
EPOCH, HORIZON, LATE = 50.0, 20000.0, 10.0
INPUTS = len(Q.FEATURES) + 2                       # and arrivals in the last epoch, the gap limit
KINDS = ('linear', 'mlp', 'gru', 'ssm')


def workloads(split, count, seed):
    """(trace arguments, gap limit). Held-out traffic lies outside the training ranges."""
    g = np.random.default_rng([seed, {'train': 0, 'validation': 1, 'bursty': 2, 'long': 3, 'steady': 4}[split]])
    out = []
    for i in range(count):
        load, burst, stay = g.uniform(0.3, 0.8), g.uniform(2, 16), np.exp(g.uniform(np.log(2e3), np.log(2e4)))
        prompt, output = 40, 40
        if split == 'bursty':
            burst, stay = g.uniform(20, 40), np.exp(g.uniform(np.log(5e3), np.log(3e4)))
        elif split == 'long':
            prompt, output = 80, 70
        elif split == 'steady':
            burst = 1.0
        out.append((dict(seed=int(g.integers(1 << 31)), load=load, burst=burst, stay=stay, prompt=prompt,
                         output=output, n=200), g.uniform(0.76, 1.1)))
    return out


def set_costs(costs):
    """Also run in every worker: a spawned process starts from the defaults."""
    for name, value in costs.items():
        setattr(Q.COST, name, value)


def cost_for(gap):
    """The gap limit is given relative to the time of a shared turn at short contexts."""
    c = Q.COST
    return Q.Cost(c.single0, c.single1, c.shared0, c.shared1, gap * c.shared0, LATE)


def inputs(x, gap):
    return np.r_[x, 10 * (gap - 0.9)]


def collect(job):
    """States along a wandering schedule, with the price of every setting from each."""
    (arguments, gap), seed, after = job
    trace, cost, g = Q.make_trace(**arguments), cost_for(gap), np.random.default_rng(seed)
    q, before, xs, prices, setting = Q.Queue(trace, cost), 0, [], [], after
    while q.finished < len(trace.arrival):
        if g.random() < 0.1:
            setting = int(g.choice(SETTINGS)) if g.random() < 0.5 else after
        xs.append(inputs(np.r_[q.observe() / Q.SCALE, q.arrived - before], gap))
        before = q.arrived
        prices.append(q.branch(SETTINGS, EPOCH, HORIZON, after))
        q.run(setting, q.now + EPOCH)
    prices = np.array(prices)
    return np.array(xs, np.float32), (prices - prices.min(1, keepdims=True)).astype(np.float32)


class Model:
    """One layer of memory (or none) and a small readout. The SSM is diagonal and linear."""
    def __init__(self, kind, seed, states=16, hidden=32):
        import torch
        torch.manual_seed(seed)
        self.kind, n, m = kind, INPUTS, len(SETTINGS)
        nn = torch.nn
        self.parts = nn.ModuleDict()
        if kind == 'linear':
            self.parts['out'] = nn.Linear(n, m)
        else:
            width = n if kind == 'mlp' else n + states
            self.parts['out'] = nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, m))
        if kind == 'gru':
            self.parts['memory'] = nn.GRU(n, states, batch_first=True)
        if kind == 'ssm':
            self.parts['input'] = nn.Linear(n, states, bias=False)
            # Memories from one epoch to about a thousand.
            self.parts.register_parameter('pole', nn.Parameter(torch.linspace(0.0, 7.0, states)))

    def __call__(self, x):
        import torch
        if self.kind == 'gru':
            x = torch.cat((x, self.parts['memory'](x)[0]), -1)
        elif self.kind == 'ssm':
            a, u, h, hs = torch.sigmoid(self.parts.pole), self.parts['input'](x), 0, []
            for t in range(x.shape[1]):
                h = a * h + (1 - a) * u[:, t]
                hs.append(h)
            x = torch.cat((x, torch.stack(hs, 1)), -1)
        return self.parts['out'](x)

    def export(self):
        return {k: v.detach().numpy().astype(float) for k, v in self.parts.state_dict().items()}


def policy(kind, w, gap):
    """The trained model in numpy, one epoch at a time, as a host would run it."""
    h = np.zeros(16)
    sigmoid = lambda v: 1 / (1 + np.exp(-v))

    def choose(q, x):
        nonlocal h
        x = inputs(x, gap)
        if kind == 'linear':
            return SETTINGS[int(np.argmin(w['out.weight'] @ x + w['out.bias']))]
        if kind == 'ssm':
            a = sigmoid(w['pole'])
            h = a * h + (1 - a) * (w['input.weight'] @ x)
        elif kind == 'gru':
            i = np.split(w['memory.weight_ih_l0'] @ x + w['memory.bias_ih_l0'], 3)
            r_, z_, n_ = np.split(w['memory.weight_hh_l0'] @ h + w['memory.bias_hh_l0'], 3)
            n_ = np.split(w['memory.weight_hh_l0'], 3)[2] @ h + np.split(w['memory.bias_hh_l0'], 3)[2]
            r, z = sigmoid(i[0] + r_), sigmoid(i[1] + z_)
            h = (1 - z) * np.tanh(i[2] + r * n_) + z * h
        v = x if kind == 'mlp' else np.r_[x, h]
        return SETTINGS[int(np.argmin(w['out.2.weight'] @ np.tanh(w['out.0.weight'] @ v + w['out.0.bias']) + w['out.2.bias']))]
    return choose


def fit(job):
    """Minimise the expected price of a softened choice; keep the best validation epoch."""
    import torch
    kind, seed, train, valid, steps, seconds = job
    torch.set_num_threads(1)
    model, started = Model(kind, seed), time.time()
    optimizer = torch.optim.Adam(model.parts.parameters(), lr=3e-3)
    # Every trace weighs the same, whatever its load.
    scaled = [[(torch.tensor(x), torch.tensor(p / (p.mean() + 1e-6))) for x, p in part] for part in (train, valid)]

    def loss(x, p):
        return (torch.softmax(-model(x), -1) * p).sum(-1).mean()
    length = min(256, min(len(x) for x, _ in scaled[0]))
    best, g, done = (np.inf, None), np.random.default_rng(seed), 0
    for step in range(steps):
        if time.time() - started > seconds:
            break
        optimizer.zero_grad()
        windows = [(i, int(g.integers(len(scaled[0][i][0]) - length + 1))) for i in g.choice(len(scaled[0]), 16)]
        loss(*(torch.stack([scaled[0][i][k][at:at + length] for i, at in windows]) for k in (0, 1))).backward()
        torch.nn.utils.clip_grad_norm_(model.parts.parameters(), 1.0)
        optimizer.step()
        done = step + 1
        if done % 100 == 0:
            with torch.no_grad():
                value = float(np.mean([loss(x[None], p[None]) for x, p in scaled[1]]))
            if value < best[0]:
                best = value, model.export()
    return kind, seed, best[0], best[1], done


def evaluate(job):
    """Price per request of every policy on one trace."""
    (arguments, gap), tuned, models, reference = job
    trace, cost, out = Q.make_trace(**arguments), cost_for(gap), {}

    def score(name, chooser):
        r = Q.play(trace, chooser, epoch=EPOCH, cost=cost)
        out[name] = [float(r[k]) for k in ('price', 'first_p50', 'first_p95', 'gap_p50', 'gap_p95', 'makespan')]
    for s in SETTINGS:
        score(f'fixed {s}', Q.fixed(s))
    score('rule by gap limit', Q.fixed(tuned['by gap'][int(np.searchsorted(tuned['edges'], gap))]))
    for kind, seed, _, weights, _ in models:
        score(f'{kind} {seed}', policy(kind, weights, gap))
    if reference:
        score('reference', Q.clairvoyant(SETTINGS, EPOCH, HORIZON, tuned['one']))
    return out


def tune(pool, jobs):
    """The best single setting, and the best for each third of the gap limits."""
    table = np.array([[r[f'fixed {s}'][0] for s in SETTINGS] for r in pool.map(evaluate, [
        (j, {'by gap': [0], 'edges': [], 'one': 0}, [], False) for j in jobs])])
    table = table / table.min(1, keepdims=True)
    gaps, edges = np.array([g for _, g in jobs]), [0.8733, 0.9867]
    thirds = np.searchsorted(edges, gaps)
    return {'one': SETTINGS[int(table.mean(0).argmin())], 'edges': edges,
            'by gap': [SETTINGS[int(table[thirds == i].mean(0).argmin())] for i in range(3)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output')
    parser.add_argument('--costs', help='JSON with single0, single1, shared0, shared1 in ms, from the card')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--train', type=int, default=160)
    parser.add_argument('--held-out', type=int, default=60)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--seconds', type=float, default=60, help='training time limit for each model')
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    costs = json.load(open(args.costs)) if args.costs else {}
    costs = {n: float(costs[n]) for n in ('single0', 'single1', 'shared0', 'shared1') if n in costs}
    set_costs(costs)
    with ProcessPoolExecutor(args.workers, initializer=set_costs, initargs=(costs,)) as pool:
        jobs = {s: workloads(s, n, 7) for s, n in (('train', args.train), ('validation', args.train // 4))}
        tuned = tune(pool, jobs['train'])
        print('tuned', tuned, flush=True)
        data = {s: list(pool.map(collect, [(j, i, tuned['one']) for i, j in enumerate(jobs[s])])) for s in jobs}
        print('states', {s: sum(len(x) for x, _ in d) for s, d in data.items()}, flush=True)
        models = list(pool.map(fit, [(k, s, data['train'], data['validation'], args.steps, args.seconds)
                                     for s in range(args.seeds) for k in KINDS]))
        for kind, seed, loss, _, done in models:
            print(kind, seed, 'validation loss %.4f' % loss, 'steps', done, flush=True)
        report = {'costs': {n: getattr(Q.COST, n) for n in ('single0', 'single1', 'shared0', 'shared1')},
                  'from_card': bool(args.costs), 'tuned': tuned, 'results': {}}
        for split in ('bursty', 'long', 'steady'):
            rows = list(pool.map(evaluate, [(j, tuned, models, True) for j in workloads(split, args.held_out, 11)]))
            report['results'][split] = rows
            summarize(split, rows, tuned)
    json.dump(report, open(args.output, 'w'))


def summarize(split, rows, tuned):
    """Mean saving against the best setting tuned on training traffic, with a paired 95% interval."""
    base = np.array([r[f"fixed {tuned['one']}"][0] for r in rows])
    named = {'decode shared (1)': ['fixed 1'], 'decode single (0)': ['fixed 0'], 'rule by gap limit': ['rule by gap limit']}
    named |= {k: [n for n in rows[0] if n.startswith(k + ' ')] for k in KINDS} | {'reference': ['reference']}
    print(split, 'against setting', tuned['one'])
    for name, columns in named.items():
        saving = 100 * (1 - np.mean([[r[c][0] for c in columns] for r in rows], 1) / base)
        print(f'  {name:18s} {saving.mean():6.2f}% ± {1.96 * saving.std(ddof=1) / len(saving)**0.5:.2f}', flush=True)


if __name__ == '__main__':
    main()

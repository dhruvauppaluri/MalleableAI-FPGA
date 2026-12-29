"""Steps chosen by the odds of every guess (E17): a small network on the host says how likely each candidate is, and the step with the
most tokens expected is taken. Against today's threshold, the table of choice.py and the ceiling. Development users only.

  odds.py LOOKS.pkl [--epochs N] [--hidden N]      LOOKS.pkl from choice.py --make; each half of the users is scored by a network of the other half
"""
import argparse, os, pickle
import numpy as np, torch
from torch import nn
from compiler.copied_guess import CopiedGuess
p = argparse.ArgumentParser(); p.add_argument('looks'); p.add_argument('--epochs', type=int, default=30); p.add_argument('--hidden', type=int, default=32); p.add_argument('--drop', default='')
a = p.parse_args(); users = pickle.load(open(a.looks, 'rb')); torch.manual_seed(0); torch.set_num_threads(2)
KEEP = 0.8
NAMES = ['lead', 'sure', 'lead2', 'sure2', 'copy', 'copy=first', 'copy=other', 'long', 'after', 'after=third', 'next', 'next=third', 'nextlong', 'first.ema', 'third.ema', 'copy.ema', 'other.ema', 'first.slow', 'copy.slow', 'start']

class Copies(CopiedGuess):
    def look(self, *then):                         # find(), and how many tokens matched
        end = [*self.text[-self.longest:], *then]
        for n in range(min(self.longest, len(end)), 1, -1):
            found = self.last.get(tuple(end[-n:]))
            if found is not None: return found, n
        return None, 0

class State:
    """What the host knows when it chooses a step."""
    def __init__(self, prompt): self.copies, self.e, self.n = Copies(prompt), dict(first=.5, third=.5, copy=.5, other=.2, firsts=.5, copys=.5), 0
    def look(self, first, other, third, lead, sure):
        copy, long = self.copies.look(); after = self.copies.look(copy)[0] if copy is not None else None
        nxt, nlong = (after, long + 1) if copy == first else self.copies.look(first); e = self.e
        x = [min(lead, 8), min(sure, 8), np.log(lead + .05), np.log(sure + .05), copy is not None, copy == first, copy == other, min(long, 12) / 4, after is not None, after is not None and after == third,
             nxt is not None, nxt == third, min(nlong, 12) / 4, e['first'], e['third'], e['copy'], e['other'], e['firsts'], e['copys'], 1 / (1 + self.n)]
        return x, copy, after, nxt
    def note(self, first, other, third, copy, true, then):
        e = self.e; self.n += 1
        def ema(k, hit, keep=KEEP): e[k] = keep * e[k] + (1 - keep) * hit
        ema('first', first == true); ema('firsts', first == true, .95); ema('other', other == true)
        if first == true and then is not None: ema('third', third == then)
        if copy is not None: ema('copy', copy == true); ema('copys', copy == true, .95); self.copies.score(first == true, copy == true)

def plans(first, other, third, copy, after, nxt):
    """(lane B, lane C, chain?) of every step the card can take today."""
    out = [(first, third, 1), (first, other, 0)]
    if copy is not None and copy != first: out.append((first, copy, 0)); out += [(copy, after, 1)] if after is not None else []
    if nxt is not None and nxt != third: out.append((first, nxt, 1))
    return out
worth = lambda q, t, u: 1 + (q[0] == t) + (q[0] == t and q[1] == u) if q[2] else 1 + (q[0] == t or q[1] == t)

def gather(group):
    X, Y, M = [], [], []                           # odds: first; other; copy (not first); third after first; after after copy; next after first
    for user in group:
        for prompt, out, words, (best, other, lead, ahead, sure) in user:
            s = State(prompt); out = list(out)
            for k in range(len(out) - 2):
                s.copies.add(out[k]); f, o, t = words[int(best[k])], words[int(other[k])], words[int(ahead[k])]; x, c, af, nx = s.look(f, o, t, lead[k], sure[k]); y, z = out[k + 1], out[k + 2]
                X.append(x); Y.append([f == y, o == y, c == y, t == z, af == z, nx == z]); M.append([1, 1, c is not None and c != f, f == y, c == y and af is not None, f == y and nx is not None and nx != t]); s.note(f, o, t, c, y, z)
    return [torch.tensor(np.array(v, np.float32)) for v in (X, Y, M)]

def fit(group):
    X, Y, M = gather(group); keep = torch.tensor([n not in a.drop.split(',') for n in NAMES]).float(); mean, dev = X.mean(0), X.std(0) + 1e-3
    net = nn.Sequential(nn.Linear(X.shape[1], a.hidden), nn.ReLU(), nn.Linear(a.hidden, 6)); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2); Z = (X - mean) / dev * keep
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=a.epochs * (len(Z) // 1024 + 1))
    for _ in range(a.epochs):
        for b in torch.randperm(len(Z)).split(1024):
            loss = (nn.functional.binary_cross_entropy_with_logits(net(Z[b]), Y[b], reduction='none') * M[b]).sum() / len(b); opt.zero_grad(); loss.backward(); opt.step(); plan.step()
    A, a0, B, b0 = [v.detach().numpy().astype(np.float64) for v in (net[0].weight, net[0].bias, net[2].weight, net[2].bias)]; mean, dev, keep = (v.numpy() for v in (mean, dev, keep))
    return lambda x: 1 / (1 + np.exp(-(B @ np.maximum(A @ ((np.array(x, float) - mean) / dev * keep) + a0, 0) + b0)))

def walk(request, how):
    prompt, out, words, (best, other, lead, ahead, sure) = request; s, out, n, k, added, steps = State(prompt), list(out), len(out), 0, 0, 0
    while k < n - 1:
        while added <= k: s.copies.add(out[added]); added += 1
        f, o, t = words[int(best[k])], words[int(other[k])], words[int(ahead[k])]; y, z = out[k + 1], out[k + 2] if k + 2 < n else None
        x, c, af, nx = s.look(f, o, t, lead[k], sure[k]); options = plans(f, o, t, c, af, nx)
        if how == 'ceiling': got = max(worth(q, y, z) for q in options)
        else:
            p1, p2, pc, p3, pa, pn = how(x); value = []
            for b, d, chain in options:
                if chain: value.append(p1 * (1 + (p3 if d == t else pn)) if b == f else pc * (1 + pa))
                else: value.append(p1 + (pc if d == c and d != o else max(p2, pc) if d == c else p2))
            got = worth(options[int(np.argmax(value))], y, z)
        s.note(f, o, t, c, y, z if got > 2 else None); steps += 1; k += got
    return n - 1, steps

results = {}
for fold in (0, 1):
    how = fit(users[fold::2])
    for name, h in dict(odds=how, ceiling='ceiling').items(): results.setdefault(name, []).append(np.array([np.sum([walk(r, h) for r in user], axis=0) for user in users[1 - fold::2]], float))
f = lambda x: x[:, 0].sum() / x[:, 1].sum()
for name, x in results.items(): x = np.concatenate(x); print(name, round(f(x), 4), [round(f(y), 4) for y in results[name]]); pass

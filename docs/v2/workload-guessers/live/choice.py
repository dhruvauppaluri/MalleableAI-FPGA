"""When to guess two tokens in a row and when to hold a second candidate: today's fixed threshold, against a table of what came right
(compiler/copied_guess.py: StepRule), and against always choosing right (the ceiling). Development users only; needs nothing new from the chip.

  choice.py LOOKS.pkl --make USERS MODEL     the looks of the guessers at every word (environment: BUILD, CHECKPOINT)
  choice.py LOOKS.pkl [--save RULE.json MODEL]   score by halves: the table of one half of the users on the other; then save the table of all
"""
import os, pickle, sys, json
import numpy as np
from bisect import bisect_right
from compiler.copied_guess import CopiedGuess, StepRule, outcome, plan
from optimizer.serving.adapt import LEAD                # in the units of the looks
if '--make' in sys.argv:
    import torch
    from optimizer.serving.adapt import DEVICE, WORDS, load_embedding, load_first
    from optimizer.serving.user_memory import RECENT, Users, load, user_vectors
    from compiler.guesser_list import follow
    out, _, users, model = sys.argv[1:5]
    E, _ = load_embedding(os.environ['CHECKPOINT']); E = E.to(DEVICE, torch.float16 if DEVICE != 'cpu' else torch.float32)
    _, ranked = load_first(os.environ['BUILD'] + '/guesser-data/s3.pt'); net, second, memory = load(model); data, found = Users([users]), []
    for user in data.users:
        z, y, later = user_vectors(net, memory, data, user, E)
        requests, at, recent = [], 0, []
        with torch.no_grad():
            for i in user:                          # user_memory.user_looks, and how far the second guess leads its own runner-up
                text = data.texts[i]; n = len(text.output); words = follow(ranked[:WORDS], text.prompt + recent); table = E[torch.tensor(words, device=DEVICE)].float()
                top = (y[at:at + n] @ table.T).topk(2, dim=-1); h, m = (torch.tensor(x).to(DEVICE).float() for x in data.states(i))
                then = (second(h / net.scale, m, table[top.indices[:, 0]], z[at:at + n]) @ table.T).topk(2, dim=-1); num = lambda x: x.cpu().double().numpy()
                requests.append((text.prompt, text.output, words, (top.indices[:, 0].cpu().numpy(), top.indices[:, 1].cpu().numpy(), num(top.values[:, 0] - top.values[:, 1]), then.indices[:, 0].cpu().numpy(), num(then.values[:, 0] - then.values[:, 1]))))
                recent = list(dict.fromkeys(text.output[::-1] + text.prompt[::-1] + recent))[:RECENT]; at += n
        found.append(requests)
    pickle.dump(found, open(out, 'wb')); sys.exit()
users = pickle.load(open(sys.argv[1], 'rb'))
EDGES = [round(LEAD * x, 4) for x in (0.15, 0.3, 0.5, 0.7, 0.9, 1.1, 1.4, 1.8, 2.4, 3.2, 4.5)]
EDGES2 = [round(LEAD * x, 4) for x in (0.3, 0.7, 1.2, 2, 3.2, 5)]
TODAY = 1.0 * LEAD

def walk(prompt, out, words, looks, rule=None, counts=None, ceiling=False):
    """(tokens, steps) by the card's rules. `counts`: note at every place what each guess would have been worth."""
    best, other, lead, ahead, sure = looks; copied = CopiedGuess(prompt); n = len(out); k = added = tokens = steps = 0
    while k < n - 1:
        while added <= k: copied.add(out[added]); added += 1
        nxt, then = out[k + 1], out[k + 2] if k + 2 < n else None; first, second, third = words[int(best[k])], words[int(other[k])], words[int(ahead[k])]
        copy = copied.find(); after = None if copy is None else copied.find(copy)
        rival = copy if copy is not None and copy != first else second
        plans = [('chain', first, third), ('fork', first, rival), after is not None and ('chain', copy, after), copy is not None and copy != first and ('fork', copy, first)]
        kept = [outcome(p[0], (nxt, then), p[1], p[2])[0] if p else 0 for p in plans]
        if counts is not None and then is not None:
            place = (bisect_right(EDGES, lead[k]), 0 if copy is None else 1 + 2 * (copy != first) + (after is not None), int(copy is not None and copied.better), bisect_right(EDGES2, sure[k]))
            counts[0][place] += 1; counts[1][place] += kept
        if ceiling: got = max(kept)
        else:
            kind, _, _, b, c = plan(copied, words, TODAY, int(best[k]), int(other[k]), lead[k], int(ahead[k]), sure[k], rule); got, _ = outcome(kind, (nxt, then), b, c)
        if copy is not None: copied.score(first == nxt, copy == nxt)
        tokens += min(got, n - 1 - k); steps += 1; k += 1 if counts is not None else got
    return tokens, steps

def fit(group, weight=25):
    """The table: in each place the step that kept the most tokens, thin places leaning on the same place without the last feature."""
    shape = (len(EDGES) + 1, 5, 2, len(EDGES2) + 1); n, kept = np.zeros(shape), np.zeros((*shape, 4))
    for user in group:
        for request in user: walk(*request, counts=(n, kept))
    wide = lambda a, axes: a.sum(axes, keepdims=True)
    mean2 = wide(kept, (0, 3)) / np.maximum(wide(n, (0, 3)), 1)[..., None]
    mean1 = (wide(kept, 3) + weight * mean2) / (wide(n, 3) + weight)[..., None]
    return (((kept + weight * mean1) / (n + weight)[..., None]).argmax(-1)).tolist()

class Rule(StepRule):                              # the looks are natural logarithms already
    def __init__(self, table):
        super().__init__(EDGES, EDGES2, table); self.edges, self.edges_ahead = EDGES, EDGES2

if '--save' in sys.argv:
    import torch; name, model = sys.argv[sys.argv.index('--save') + 1:][:2]; model = torch.load(model, weights_only=True)      # the integer scores leave out the trained scales
    json.dump(dict(edges=EDGES, edges_ahead=EDGES2, ahead_scale=float(model['state']['scale'] / model['second']['scale']), table=fit(users)), open(name, 'w')); print('saved')
results, draw = {}, np.random.default_rng(0)
for fold in (0, 1):
    rule = Rule(fit(users[fold::2])); test = users[1 - fold::2]
    for name, options in dict(today={}, rule=dict(rule=rule), ceiling=dict(ceiling=True)).items():
        results.setdefault(name, []).append(np.array([np.sum([walk(*r, **options) for r in user], axis=0) for user in test], float))
results = {k: np.concatenate(v) for k, v in results.items()}; a = results['today']; f = lambda x: x[:, 0].sum() / x[:, 1].sum()
for name, x in results.items():
    boot = [f(x[i]) / f(a[i]) - 1 for i in (draw.integers(len(a), size=len(a)) for _ in range(3000))]
    print(f'{name:12} {f(x):.3f} {100 * (f(x) / f(a) - 1):+.2f}% [{100 * np.percentile(boot, 2.5):+.2f}, {100 * np.percentile(boot, 97.5):+.2f}] worst user {100 * ((x[:, 0] / x[:, 1]) / (a[:, 0] / a[:, 1]) - 1).min():+.1f}%')

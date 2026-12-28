"""Where the better first guess of live learning goes on the coding sessions: python sessions_where.py WAY (environment as sessions_why.py)."""
import json, os, sys
import numpy as np, torch
from types import SimpleNamespace as NS
from compiler.copied_guess import CopiedGuess
from optimizer.serving import adapt as base, adapt_online as ao, coding_sessions as cs
R = os.environ['BUILD'] + '/'
S, way = R + 'workload-guessers/sessions', sys.argv[1]
ctx = ao._context(NS(checkpoint=os.environ['CHECKPOINT'], first=R + 'guesser-data/s3.pt', second=R + 'guesser-data/t3.pt', data=S))
words = ctx.ranked[:base.WORDS]
wordarr = np.asarray(words)
W = base.Workload(f'{S}/{way}')
frozen, live = (ao.Learner(ctx.first, ctx.second, words, ctx.embedding, ctx.deviation) for _ in range(2))
live.W, live.rule, live.eta = None, 'soft', 3e-4
kept = {'deployed': [], 'learned': []}
for text in W.texts:
    stream = ao.stream_of(W, [text], ctx.first, ctx.embedding, ctx.deviation)
    for name, learner in (('deployed', frozen), ('learned', live)):
        kept[name].append(learner.run(stream, [(0, stream.n)], learn=False))
    with torch.no_grad():
        for a in range(0, stream.n, 16):
            live.learn(stream, a, min(a + 16, stream.n))
looks = {name: tuple(np.concatenate([x[i] for x in parts]) for i in range(4)) for name, parts in kept.items()}
nxt = np.concatenate([t.output[1:] + [-1] for t in W.texts])
after = np.concatenate([t.output[2:] + [-1, -1][:min(2, len(t.output))] for t in W.texts])[:len(nxt)]
copy_right, copied_place = [], []                  # at every position: the request's own copy is in use and right
for t in W.texts:
    c = CopiedGuess(t.prompt)
    for i, token in enumerate(t.output):
        c.add(token)
        g = c.find()
        copied_place.append(g is not None)
        copy_right.append(i + 1 < len(t.output) and g == t.output[i + 1])
copy_right, copied_place = np.array(copy_right), np.array(copied_place)
for name, (best, other, lead, ahead) in looks.items():
    a, b, c = wordarr[best] == nxt, wordarr[other] == nxt, wordarr[ahead] == after
    print(way, name, f'first {a.mean():.3f} runner-up {b.mean():.3f} either {(a | b).mean():.3f} | first right where no copy exists {a[~copied_place].mean():.3f}, where the copy is right '
          f'{a[copy_right].mean():.3f}, where it is wrong {a[copied_place & ~copy_right].mean():.3f} | second right after a right first {c[a].mean():.3f} | lead over ln 2 {(lead >= base.LEAD).mean():.3f}, '
          f'first right then {a[lead >= base.LEAD].mean():.3f}')
print('places: no copy %.3f, copy right %.3f, copy wrong %.3f' % ((~copied_place).mean(), copy_right.mean(), (copied_place & ~copy_right).mean()))
for copies in (True, False):
    rows = {}
    for name, found in looks.items():
        for mult in (.5, 1., 2., 3.):
            r = base.walk(W.texts, found, words, None, base.LEAD * mult, copies)
            rows[name, mult] = sum(x['tokens'] for x in r) / sum(x['steps'] for x in r)
    ref = rows['deployed', 1.]
    print(way, 'copies' if copies else 'no copies', f'today {ref:.3f}', ' '.join(f'{n[0]} x{m}: {100*(v/ref-1):+.1f}%' for (n, m), v in rows.items()))

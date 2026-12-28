"""Development on the 12 coding sessions (used before, so nothing here is a test): lists.py apart|chat
A word list that follows the request (its tokens, then the user's recent ones, take the places of the rarest words), and catching up from the deployed guesser."""
import json, os, sys, time
import numpy as np, torch
from compiler.copied_guess import CopiedGuess
from optimizer.serving import adapt as base, coding_sessions as cs
R = os.environ['BUILD'] + '/'
S, way = R + 'workload-guessers/sessions/', sys.argv[1]
embedding, deviation = base.load_embedding(os.environ['CHECKPOINT'])
first, ranked = base.load_first(R + 'guesser-data/s3.pt')
second = base.load_second(R + 'guesser-data/t3.pt')
rows, W = json.load(open(f'{S}{way}.json')), base.Workload(S + way)


def listed(*wanted):
    """The deployed list with the tokens of `wanted` that it lacks in the places of its rarest words."""
    need = list(dict.fromkeys(t for tokens in wanted for t in tokens))
    keep = set(need)
    out = [t for t in ranked[:base.WORDS]]
    have = set(out)
    new = [t for t in need if t not in have]
    free = [i for i in range(base.WORDS - 1, -1, -1) if out[i] not in keep][:len(new)]
    for i, t in zip(free, new):
        out[i] = t
    return out, len(new)


arms, added = {}, {}
own, history, spent = first, [], 0.
for i, text in enumerate(W.texts):
    if i % 48 == 0 and i:
        seen = W.texts[:i]
        words, _ = listed([t for x in seen for t in x.output])
        own, seconds, _ = base.fit_whole(first, base.make_data(W, base.pairs(seen, 1), embedding), base.table_of(embedding, words), deviation, 1e-4, 300, 1)
        spent += seconds
    inputs = base.gather(W, [text])
    lists = {'deployed': (ranked[:base.WORDS], 0), 'request': listed(text.prompt), 'request+history': listed(text.prompt, history)}
    for name, net, key in (('today', first, 'deployed'), ('list: request', first, 'request'), ('list: request+history', first, 'request+history'),
                           ('own', own, 'deployed'), ('own, list: request', own, 'request'), ('own, list: both', own, 'request+history')):
        words, new = lists[key]
        looks = base.looks(net, second, inputs, embedding, words)
        r = cs.walk_request(base, text, looks, words, CopiedGuess)
        nxt, index = np.array(text.output[1:]), np.asarray(words)
        arms.setdefault(name, []).append(dict(session=rows[i]['session'], tokens=r['tokens'], steps=r['steps'], right=int((index[looks[0][:-1]] == nxt).sum()),
                                              outside=int((~np.isin(nxt, index)).sum()), places=len(nxt)))
        added.setdefault(name, []).append(new)
    history = list(dict.fromkeys(text.output[::-1] + text.prompt[::-1] + history))[:3000]
for name, recs in arms.items():
    places = sum(r['places'] for r in recs)
    line = f'{way} {name:22s} {sum(r["tokens"] for r in recs)/sum(r["steps"] for r in recs):.3f} first {sum(r["right"] for r in recs)/places:.3f} outside {sum(r["outside"] for r in recs)/places:.3f} new rows {np.median(added[name]):.0f}'
    if name != 'today':
        c = cs.paired(recs, arms['today'], range(12))
        line += f' {100*(c["ratio"]-1):+.1f}% [{100*(c["low"]-1):+.1f}, {100*(c["high"]-1):+.1f}] by three {[round(100*(cs.paired(recs, arms["today"], range(3*g, 3*g+3))["ratio"]-1), 1) for g in range(4)]}'
    print(line)
print(f'training {spent:.0f} s in all')

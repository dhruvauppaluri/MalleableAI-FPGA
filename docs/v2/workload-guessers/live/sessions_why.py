"""Why kept copies fail on the fresh coding sessions, and learning while serving on the same sessions with the rule of E5 unchanged.

  BUILD=... CHECKPOINT=... PYTHONPATH=. python docs/v2/workload-guessers/live/sessions_why.py OUT.json

best of both: an oracle that takes the kept copy only where it is right and the request's own is not: no rule for choosing can do better.
fill: the kept copy only where the request has none of its own, judged on those places alone (thought of after the result, so exploratory).
learned: word scores learned from all earlier requests (rate 3e-4, every 16 tokens), used where they were right more often lately.
"""
import json, os, sys, time
import numpy as np, torch
from types import SimpleNamespace as NS
from compiler.copied_guess import CopiedGuess, CopyMemory, KeptCopies
from optimizer.serving import adapt as base, adapt_online as ao, coding_sessions as cs
R = os.environ['BUILD'] + '/'
S = R + 'workload-guessers/sessions'
ctx = ao._context(NS(checkpoint=os.environ['CHECKPOINT'], first=R + 'guesser-data/s3.pt', second=R + 'guesser-data/t3.pt', data=S))
words = ctx.ranked[:base.WORDS]
wordarr = np.asarray(words)


class Best(KeptCopies):
    future = ()

    def find(self, *then):
        place = len(self.text) + len(then)
        right = self.future[place] if place < len(self.future) else None
        own, kept = self.own.find(*then), self.kept.find(*then)
        return kept if kept == right and own != right and right is not None else own


class Fill(KeptCopies):
    def add(self, token):
        guess = self.kept.find()
        if guess is not None and self.own.find() is None:
            self.trust = .9 * self.trust + .1 * (guess == token)
        self.own.add(token)
        self.kept.add(token)

    def find(self, *then):
        own = self.own.find(*then)
        return self.kept.find(*then) if own is None and self.trust > self.needed else own


def gate(f, g, text):
    nxt = np.array(text.output[1:] + [-1])
    rf, rg, use, ef, eg = wordarr[f[0]] == nxt, wordarr[g[0]] == nxt, np.zeros(len(nxt), bool), .5, .5
    for i in range(len(nxt)):
        use[i], ef, eg = eg > ef, .95 * ef + .05 * rf[i], .95 * eg + .05 * rg[i]
    return tuple(np.where(use, y, x) for x, y in zip(f, g)), rf[:-1].sum(), rg[:-1].sum()


report = {}
for way in cs.WAYS:
    start, rows, W = time.time(), json.load(open(f'{S}/{way}.json')), base.Workload(f'{S}/{way}')
    frozen = ao.Learner(ctx.first, ctx.second, words, ctx.embedding, ctx.deviation)
    live = ao.Learner(ctx.first, ctx.second, words, ctx.embedding, ctx.deviation)
    live.W, live.rule, live.eta = None, 'soft', 3e-4
    memories = {arm: CopyMemory() for arm in ('best of both', 'fill', 'learned + proven')}
    got, right, answers = {}, np.zeros(3), []
    for text, row in zip(W.texts, rows):
        stream = ao.stream_of(W, [text], ctx.first, ctx.embedding, ctx.deviation)
        spans = [(0, stream.n)]
        f, g = frozen.run(stream, spans, learn=False), live.run(stream, spans, learn=False)
        both, a, b = gate(f, g, text)
        right += a, b, len(text.output) - 1

        def best(prompt):
            made = Best(prompt, memories['best of both'])
            made.future = text.prompt + text.output
            return made
        arms = {'today': (f, CopiedGuess), 'best of both': (f, best), 'fill': (f, lambda p: Fill(p, memories['fill'])),
                'learned, always': (g, CopiedGuess), 'learned': (both, CopiedGuess),
                'learned + proven': (both, lambda p: KeptCopies(p, memories['learned + proven']))}
        for arm, (looks, make) in arms.items():
            r = cs.walk_request(base, text, looks, words, make)
            got.setdefault(arm, []).append(dict(session=row['session'], place=row['place'], turn=row['turn'], tokens=r['tokens'], steps=r['steps']))
        with torch.no_grad():
            for a in range(0, stream.n, 16):
                live.learn(stream, a, min(a + 16, stream.n))
    report[way] = {}
    for arm, recs in got.items():
        total = [sum(r[k] for r in recs) for k in ('tokens', 'steps')]
        info = dict(tokens_a_step=total[0] / total[1])
        if arm != 'today':
            info.update(cs.paired(recs, got['today'], range(12)))
            info['session_ratio'] = [cs.ratio(cs.group(recs, lambda r: r['session'])[s], cs.group(got['today'], lambda r: r['session'])[s]) for s in range(12)]
        report[way][arm] = info
        print(way, f'{arm:17s} {info["tokens_a_step"]:.3f}', '' if arm == 'today' else
              f'{100*(info["ratio"]-1):+.1f}% [{100*(info["low"]-1):+.1f}, {100*(info["high"]-1):+.1f}] sessions {[round(100*(x-1), 1) for x in info["session_ratio"]]}', flush=True)
    report[way]['first guess right'] = dict(deployed=right[0] / right[2], learned=right[1] / right[2])
    print(way, 'first guess right: deployed %.4f learned %.4f' % (right[0] / right[2], right[1] / right[2]), f'{time.time()-start:.0f} s', flush=True)
json.dump(report, open(sys.argv[1], 'w'), indent=1)

"""The most a perfect choice between the guesses the card already has would give (it reads the answer, so it is a ceiling): python sessions_choice.py WAY"""
import json, os, sys
import numpy as np
from types import SimpleNamespace as NS
from compiler.copied_guess import CopiedGuess, outcome
from optimizer.serving import adapt as base, adapt_online as ao, coding_sessions as cs
R = os.environ['BUILD'] + '/'
S, way = R + 'workload-guessers/sessions', sys.argv[1]
ctx = ao._context(NS(checkpoint=os.environ['CHECKPOINT'], first=R + 'guesser-data/s3.pt', second=R + 'guesser-data/t3.pt', data=S))
words, W = ctx.ranked[:base.WORDS], base.Workload(f'{S}/{way}')
rows, real = json.load(open(f'{S}/{way}.json')), base.plan


def choices(copied, best, other, ahead):
    first, second, third = words[best], words[other], words[ahead]
    copy = copied.find()
    out = [('chain', 'guess', 'ahead', first, third), ('fork', 'guess', 'other', first, second)]
    if copy is not None:
        after = copied.find(copy)
        out += [('chain', 'copy', 'copy2', copy, after)] if after is not None else []
        out += [('fork', 'copy', 'guess', copy, first)] if copy != first else []
    return out


def perfect(copied, _, wanted, best, other, lead, ahead):
    at = len(copied.text)
    nxt = (copied.future + [-1, -1])[at:at + 2]
    return max(choices(copied, best, other, ahead), key=lambda c: outcome(c[0], nxt, c[3], c[4])[0])


recs = {'today': [], 'perfect': []}
for text, row in zip(W.texts, rows):
    stream = ao.stream_of(W, [text], ctx.first, ctx.embedding, ctx.deviation)
    looks = ctx.frozen_learner.run(stream, [(0, stream.n)], learn=False)

    def make(prompt):
        copied = CopiedGuess(prompt)
        copied.future = text.prompt + text.output
        return copied
    for name, rule in (('today', real), ('perfect', perfect)):
        base.plan = rule
        r = cs.walk_request(base, text, looks, words, make)
        recs[name].append(dict(session=row['session'], tokens=r['tokens'], steps=r['steps']))
base.plan = real
c = cs.paired(recs['perfect'], recs['today'], range(12))
print(way, 'today %.3f' % (sum(r['tokens'] for r in recs['today']) / sum(r['steps'] for r in recs['today'])), 'perfect choice %+.1f%% [%+.1f, %+.1f]' % tuple(100 * (c[k] - 1) for k in ('ratio', 'low', 'high')))

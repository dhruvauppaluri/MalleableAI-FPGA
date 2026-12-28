"""A guesser for a narrower use (python, code, documents, questions), and one that also catches up on the user's own sessions.

  focus.py fit             fits the word list and the first guesser on the train requests of the four workloads (rate 1e-4, 1,000 steps)
  focus.py score apart|chat   scores the coding sessions in order; the arm `own` trains on from there on all earlier sessions after every
                           third one (rate 1e-4, 300 steps). The settings are those chosen most often in E4, not tuned on the sessions.
Environment as sessions_why.py. Copies are today's in every arm.
"""
from collections import Counter
import json, os, sys, time
import numpy as np, torch
from compiler.copied_guess import CopiedGuess
from optimizer.serving import adapt as base, coding_sessions as cs
R = os.environ['BUILD'] + '/'
D, S = R + 'workload-guessers/data/', R + 'workload-guessers/sessions/'
FOCUS, POSITIONS = ('python', 'code', 'documents', 'questions'), 90000
embedding, deviation = base.load_embedding(os.environ['CHECKPOINT'])
first, ranked = base.load_first(R + 'guesser-data/s3.pt')


def counts_of(texts):
    return Counter(t for text in texts for t in text.output)


if sys.argv[1] == 'fit':
    loaded = {name: base.Workload(D + name) for name in FOCUS}
    count = counts_of([t for w in loaded.values() for t in w.part('train')])
    words = base.word_list(count, ranked)
    data = base.mix_data(loaded, POSITIONS, 1, embedding)
    net, seconds, losses = base.fit_whole(first, data, base.table_of(embedding, words), deviation, 1e-4, 1000, 1)
    torch.save(dict(state=net.module.state_dict(), scale=net.scale, words=words, blocks=1, counts=dict(count)), S + 'focus.pt')
    print(f'fitted on {len(data.h)} positions in {seconds:.0f} s, loss {losses[0]} to {losses[-1]}')
    sys.exit()

way = sys.argv[1 + 1]
second = base.load_second(R + 'guesser-data/t3.pt')
focus, words = base.load_first(S + 'focus.pt')
count = Counter(torch.load(S + 'focus.pt', weights_only=True)['counts'])
rows, W = json.load(open(f'{S}{way}.json')), base.Workload(S + way)
deployed = ranked[:base.WORDS]
everything = base.gather(W, W.texts)
offset = np.r_[0, np.cumsum([len(t.output) for t in W.texts])]


def run(net, listed, chosen):
    recs, right, outside, places = [], 0, 0, 0
    a, b = offset[chosen[0]], offset[chosen[-1] + 1]
    found = base.looks(net, second, tuple(x[a:b] for x in everything), embedding, listed)
    index = np.asarray(listed)
    for i in chosen:
        text, part = W.texts[i], slice(offset[i] - a, offset[i + 1] - a)
        mine = tuple(x[part] for x in found)
        r = cs.walk_request(base, text, mine, listed, CopiedGuess)
        nxt = np.array(text.output[1:])
        right, outside, places = right + (index[mine[0][:-1]] == nxt).sum(), outside + (~np.isin(nxt, index)).sum(), places + len(nxt)
        recs.append(dict(session=rows[i]['session'], tokens=r['tokens'], steps=r['steps'], right=int(right), outside=int(outside), places=places))
    return recs, right, outside, places


groups = [[i for i, r in enumerate(rows) if r['session'] // 3 == g] for g in range(4)]
arms = {name: ([], np.zeros(3)) for name in ('today', 'word list', 'focus', 'own')}
own, own_words, spent = focus, words, 0
for g, chosen in enumerate(groups):
    for name, net, listed in (('today', first, deployed), ('word list', first, words), ('focus', focus, words), ('own', own, own_words)):
        recs, *numbers = run(net, listed, chosen)
        arms[name][0].extend(recs)
        arms[name][1][:] += numbers
    if g < 3:
        seen = [W.texts[i] for part in groups[:g + 1] for i in part]
        mine = counts_of(seen)
        own_words = base.word_list(Counter({t: count[t] + 1000000 * (t in mine) for t in {*count, *mine}}), ranked)
        data = base.make_data(W, base.pairs(seen, 1), embedding)
        own, seconds, _ = base.fit_whole(focus, data, base.table_of(embedding, own_words), deviation, 1e-4, 300, 1)
        spent += seconds
report = {}
for name, (recs, (right, outside, places)) in arms.items():
    total = sum(r['tokens'] for r in recs) / sum(r['steps'] for r in recs)
    report[name] = dict(tokens_a_step=total, first_right=right / places, outside=outside / places)
    line = f'{way} {name:10s} {total:.3f} first right {right/places:.3f} outside {outside/places:.3f}'
    if name != 'today':
        c = cs.paired(recs, arms['today'][0], range(12))
        by = [cs.paired(recs, arms['today'][0], range(3 * g, 3 * g + 3))['ratio'] for g in range(4)]
        report[name].update(c, by_three=by)
        line += f' {100*(c["ratio"]-1):+.1f}% [{100*(c["low"]-1):+.1f}, {100*(c["high"]-1):+.1f}] by three sessions {[round(100*(x-1), 1) for x in by]}'
    print(line)
c = cs.paired([r for r in arms['own'][0] if r['session'] > 2], [r for r in arms['focus'][0] if r['session'] > 2], range(3, 12))
report['own over focus'] = c
print(way, f'own over focus, sessions 4 to 12: {100*(c["ratio"]-1):+.1f}% [{100*(c["low"]-1):+.1f}, {100*(c["high"]-1):+.1f}], training {spent:.0f} s in all')
json.dump(report, open(f'{S}focus-{way}.json', 'w'), indent=1)

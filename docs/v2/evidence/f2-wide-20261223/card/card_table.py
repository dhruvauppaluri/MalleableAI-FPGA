# Card results of the eight unseen prompts: speeds, gains, and the time the fitted lines predict.
import json, numpy as np
S = 'docs/v2/evidence/f2-wide-20261223/card/'; K = ['code-edit','code-explain','correct','new-code','open-question','story','summarise','to-json']; P = ['never','copy','head-0','gru-0','ssm-0']
T = {}; words = 0; err = []
for k in K:
    for p in P:
        q = json.load(open(f'{S}n-{k}-{p}.json')); n = len(q['kinds']); c = np.median(np.array(q['cycles']), 0) / 250e3; words += q['checked_words']; T[k, p] = c[-n:].sum(); ctx = q['prompt_lengths'][0]; f = 0
        for t, x in zip(q['turns'][-n:], q['kinds']): f += (8.870 + .03946 * ctx) if x else 5.671 + .01973 * ctx; ctx += t[0][1]
        err.append(f / T[k, p] - 1); T[k, p, 'r'] = q['kinds'].count(2); T[k, p, 'w'] = q['kinds'].count(1); T[k, 'len'] = q['prompt_lengths'][0]; assert q['decode_steps'] == 160
print('words', words, 'prediction error %.3f%% to %.3f%%' % (100 * min(err), 100 * max(err)))
for k in K: print('%-14s' % k, T[k, 'len'], ' '.join('%6.1f' % (160e3 / T[k, p]) for p in P), ' ', ' '.join('%d/%d' % (T[k, p, 'r'], T[k, p, 'w']) for p in P[1:]))
tot = {p: sum(T[k, p] for k in K) for p in P}; print('all', ' '.join('%6.1f' % (8 * 160e3 / tot[p]) for p in P), ' gains', ' '.join('%+.2f%%' % (100 * (tot['never'] / tot[p] - 1)) for p in P))
g = np.random.default_rng(0).integers(0, 8, (4000, 8)); A = {p: np.array([T[k, p] for k in K]) for p in P}
for p in P[1:]: r = A['never'][g].sum(1) / A[p][g].sum(1) - 1; print(p, 'interval over prompts %+.2f %+.2f' % tuple(100 * np.quantile(r, (.025, .975))))

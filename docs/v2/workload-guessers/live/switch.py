"""A programmer turns to Spanish: what does a guesser tailored to coding lose, and how fast does it come back? (development, not a test)
The tailored guesser was trained on from the deployed one on the 12 coding sessions, and its list holds the user's words. Spanish requests: texts of the
deployed guesser's own training, which favours the deployed one."""
import json, os
import numpy as np, torch
from compiler.copied_guess import CopiedGuess
from optimizer.serving import adapt as base, coding_sessions as cs
R = os.environ['BUILD'] + '/'
S = R + 'workload-guessers/sessions/'
embedding, deviation = base.load_embedding(os.environ['CHECKPOINT'])
first, ranked = base.load_first(R + 'guesser-data/s3.pt')
second = base.load_second(R + 'guesser-data/t3.pt')
deployed = ranked[:base.WORDS]


def listed(wanted, start=deployed):
    out, need = list(start), list(dict.fromkeys(wanted))
    have, keep = set(out), set(need)
    new = [t for t in need if t not in have]
    free = [i for i in range(base.WORDS - 1, -1, -1) if out[i] not in keep][:len(new)]
    for i, t in zip(free, new):
        out[i] = t
    return out


code = base.Workload(S + 'apart')
history = list(dict.fromkeys(t for x in code.texts[::-1] for t in x.output + x.prompt))
own, _, _ = base.fit_whole(first, base.make_data(code, base.pairs(code.texts, 1), embedding), base.table_of(embedding, listed(history[:3000])), deviation, 1e-4, 300, 1)
count = code.counts(code.texts)
only_code = base.word_list(count, [t for t in ranked if t in set(ranked[:4000])] + [t for t in range(100000, 151000)])     # a list cut down hard to code: the case asked about
texts = []
for name in ('own-0-000', 'own-0-001'):
    rows, final, middle = json.load(open(R + f'guesser-data/mac/{name}.json')), *(np.load(R + f'guesser-data/mac/{name}{x}.npy', mmap_mode='r') for x in ('', '-21'))
    at = np.r_[0, np.cumsum([len(r['output']) for r in rows])]
    texts += [(base.Text('dev', r['prompt'], r['output'], slice(0, len(r['output']))), np.array(final[at[i]:at[i + 1]]), np.array(middle[at[i]:at[i + 1]]))
              for i, r in enumerate(rows) if r['task'] == 'Spanish' and len(r['output']) > 60]
texts = texts[:60]


def live(net, text, h, m, start, others=()):
    """Looks with a list that takes in every word of the request at once and of the answer as it comes (every 8 tokens)."""
    parts, out, tok = [], [], np.asarray(text.output)
    for a in range(0, len(tok), 8):
        words = listed([*text.prompt, *text.output[:a + 1], *others], start)
        found = base.looks(net, second, (h[a:a + 8], m[a:a + 8], tok[a:a + 8]), embedding, words)
        index = np.asarray(words)
        parts.append((index[found[0]], index[found[1]], found[2], index[found[3]]))
    return tuple(np.concatenate(x) for x in zip(*parts))


everything = list(range(len(embedding)))             # looks as tokens: the list is the whole vocabulary
arms = {}
trust = [.5, .5]
for text, h, m in texts:
    tok, nxt = np.asarray(text.output), np.array(text.output[1:] + [-1])

    def fixed(net, words):
        found, index = base.looks(net, second, (h, m, tok), embedding, words), np.asarray(words)
        return index[found[0]], index[found[1]], found[2], index[found[3]]
    today, tailored = fixed(first, deployed), fixed(own, listed(history[:3000]))
    free, mine = live(first, text, h, m, deployed), live(own, text, h, m, listed(history[:3000]))
    use = np.zeros(len(tok), bool)
    for i in range(len(tok)):
        use[i] = trust[1] > trust[0]
        trust = [.95 * trust[0] + .05 * (free[0][i] == nxt[i]), .95 * trust[1] + .05 * (mine[0][i] == nxt[i])]
    looks = {'today': today, 'cut down to code, stuck': fixed(own, only_code), 'cut down to code, words come back': live(own, text, h, m, only_code),
             'tailored, stuck': tailored, 'tailored, words come back': mine, 'tailored + base kept, proves itself': tuple(np.where(use, y, x) for x, y in zip(free, mine))}
    for name, found in looks.items():
        r = cs.walk_request(base, text, found, everything, CopiedGuess)
        arms.setdefault(name, []).append((r['tokens'], r['steps'], *[(found[0][a:b] == nxt[a:b]).mean() for a, b in ((0, 32), (32, 10**6))]))
ref = np.array(arms['today'], float)
for name, rows in arms.items():
    x = np.array(rows, float)
    gain = lambda s: 100 * ((x[s, 0].sum() / x[s, 1].sum()) / (ref[s, 0].sum() / ref[s, 1].sum()) - 1)
    print(f'{name:38s} {x[:, 0].sum()/x[:, 1].sum():.3f} {gain(slice(None)):+.1f}% | request 1-3 {gain(slice(0, 3)):+.1f}% 4-20 {gain(slice(3, 20)):+.1f}% 21-60 {gain(slice(20, None)):+.1f}% | first right: first 32 tokens {np.nanmean(x[:, 2]):.3f}, later {np.nanmean(x[:, 3]):.3f}')
print(len(texts), 'requests', int(ref[:, 0].sum()), 'tokens')

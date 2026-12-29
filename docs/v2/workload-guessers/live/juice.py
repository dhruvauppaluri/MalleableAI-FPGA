"""What more can be tailored to the user: a better list, the list changed during an answer, learning from the user's own requests.

  juice.py OUT.json USERS MODEL ARMS [--limit N] [--skip N]      (environment: BUILD, CHECKPOINT)

Development users only. ARMS, comma separated: base (list between requests), oracle (every word of the answer is in the list: the ceiling of
any list), near (words of the training texts most like the user's recent text), live (the answer's own words enter the list as they appear),
learn-RATE-STEPS (after each request, STEPS updates at RATE on the user's requests so far; the guessers of the next request),
lead-X (a chain when the lead is at least X times today's threshold).
"""
import argparse, copy, json, os, sys, time
from collections import Counter
import numpy as np, torch
from torch import nn
from compiler.guesser_list import follow
from optimizer.serving import adapt
from optimizer.serving.adapt import DEVICE, WORDS, load_embedding, load_first, load_second
from optimizer.serving.user_memory import RECENT, Users, load, over, user_looks, vectors
from optimizer.serving.stream_train import WIDTH
p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('users'); p.add_argument('model'); p.add_argument('arms'); p.add_argument('--limit', type=int); p.add_argument('--skip', type=int, default=0)
a = p.parse_args(); R = os.environ['BUILD'] + '/'
embedding, deviation = load_embedding(os.environ['CHECKPOINT']); embedding = embedding.to(DEVICE, torch.float16 if DEVICE != 'cpu' else torch.float32)
(old, ranked), old2, data = load_first(R + 'guesser-data/s3.pt'), load_second(R + 'guesser-data/t3.pt'), Users([a.users])
base, base2, _ = load(a.model); ranked = ranked[:WORDS]
arms = a.arms.split(',')

if 'near' in arms:                                 # a library of texts: the training users' answers, one bag of words each
    rows = json.load(open(R + 'workload-guessers/users/train.json')); bags = [set(r['prompt'][-1500:]) | set(r['output']) for r in rows]
    seen = Counter(w for b in bags for w in b); value = {w: np.log(len(bags) / n) for w, n in seen.items()}
    holds = {}
    for k, b in enumerate(bags):
        for w in b:
            if seen[w] < len(bags) * 0.2: holds.setdefault(w, []).append(k)
    size = np.sqrt([sum(value[w] ** 2 for w in b) for b in bags]) + 1
    def near(recent, texts=40, room=1500):
        points = np.zeros(len(bags))
        for w in recent:
            if w in holds: points[holds[w]] += value[w] ** 2
        votes = Counter()
        for k in np.argsort(-points / size)[:texts]:
            for w in bags[k]: votes[w] += 1
        have = set(ranked); return [w for w, n in votes.most_common() if w not in have and n > 1][:room]

@torch.no_grad()
def looks(net, second, i, words, late=False):
    text = data.texts[i]; h, m = (torch.tensor(x).to(DEVICE) for x in data.states(i)); out = torch.tensor(text.output, device=DEVICE)
    z, y = vectors(net, h, embedding[out], m); table = embedding[torch.tensor(words, device=DEVICE)].float(); score = y @ table.T; mask = None
    if late:                                       # a word added at place k can be guessed from place k + 1 on
        place = {w: k for k, w in reversed(list(enumerate(text.output)))}; mask = torch.tensor([place.get(w, 0) if k >= late else -1 for k, w in enumerate(words)], device=DEVICE)
        gone = torch.arange(len(out), device=DEVICE)[:, None] < mask[None]; score = score.masked_fill(gone, -1e9)
    top = score.topk(2, dim=-1); ahead = second(h.float() / net.scale, m.float(), table[top.indices[:, 0]], z) @ table.T
    if late: ahead = ahead.masked_fill(gone, -1e9)
    return top.indices[:, 0].cpu().numpy(), top.indices[:, 1].cpu().numpy(), (top.values[:, 0] - top.values[:, 1]).cpu().double().numpy(), ahead.argmax(-1).cpu().numpy()

def learn(net, second, optimizer, user, now, steps, draw, picks=1024):
    """`steps` updates on the requests user[:now + 1]: half of the places from the newest three, half from all before."""
    parts = []
    for i in user[:now + 1]:
        h, m = data.states(i); out = np.array(data.texts[i].output); n = len(out) - 2
        if n > 0: parts.append((h[:n], m[:n], out[:n], out[1:n + 1], h[1:n + 1], h[2:n + 2]))
    fresh = sum(len(x[2]) for x in parts[-3:]); h, m, tok, nxt, want, later = (np.concatenate(x) for x in zip(*parts)); total = len(tok)
    table = embedding[torch.tensor(np.unique(np.concatenate([ranked, nxt, *[data.texts[i].output for i in user[:now + 1]]])), device=DEVICE)].float()
    for _ in range(steps):
        k = np.concatenate([draw.integers(total - fresh, total, picks // 2), draw.integers(0, total, picks // 2)])
        f = lambda x: torch.from_numpy(np.asarray(x[k])).to(DEVICE)
        H, M, W1, W2 = f(h), f(m), f(want).float(), f(later).float(); z, y = vectors(net, H, embedding[f(tok)], M)
        y2 = second(H.float() / net.scale, M.float(), embedding[f(nxt)].float(), z)
        miss = lambda y, w: -(((w * deviation) @ table.T).softmax(-1) * (y @ table.T).log_softmax(-1)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True); (miss(y, W1) + 0.5 * miss(y2, W2)).backward()
        nn.utils.clip_grad_norm_([q for g in optimizer.param_groups for q in g['params']], 1.0); optimizer.step()

results, times = {k: [] for k in ['today', *arms]}, []
for number, user in list(enumerate(data.users))[a.skip:][:a.limit]:
    began = time.time()
    for arm in results:
        net, second = (old, old2) if arm == 'today' else (base, base2); recent = []
        if arm.startswith('learn'):
            rate, steps = arm[6:].rsplit('-', 1)
            net, second = copy.deepcopy(base), copy.deepcopy(base2); net.module.train().requires_grad_(True); second.train().requires_grad_(True)
            optimizer = torch.optim.AdamW([*net.module.parameters(), *second.parameters()], lr=float(rate), weight_decay=0.0); draw = np.random.default_rng(1)
        for j, i in enumerate(user):
            text = data.texts[i]; wanted = text.prompt + recent; late = False
            if arm == 'near': wanted = wanted + near(set(wanted[:4000]))
            if arm == 'oracle': wanted = text.output + wanted
            words = ranked if arm == 'today' else follow(ranked, wanted)
            if arm == 'live':
                have = set(words); new = [w for w in dict.fromkeys(text.output) if w not in have]; late = len(words); words = words + new
            r = adapt.walk([text], looks(net, second, i, words, late), words, None, adapt.LEAD * (float(arm[5:]) if arm.startswith('lead') else 1))[0]
            results[arm].append(dict(user=number, place=data.rows[i].get('place', 0), main=data.rows[i].get('main'), kind=data.rows[i].get('kind'), tokens=r['tokens'], steps=r['steps'], missing=len(set(text.output) - set(words)) if not late else 0))
            recent = list(dict.fromkeys(text.output[::-1] + text.prompt[::-1] + recent))[:RECENT]
            if arm.startswith('learn') and j + 1 < len(user):
                t = time.time(); learn(net, second, optimizer, user, j, int(steps), draw); times.append(time.time() - t)
    print('user', number, round(time.time() - began), 's', flush=True)
json.dump(results, open(a.out, 'w'))
say = lambda c: '%+.1f%% [%+.1f, %+.1f] worst %+.1f' % tuple(100 * (x - 1) for x in (c['ratio'], c['low'], c['high'], min(c['users'])))
for arm in results:
    if arm == 'today': continue
    bins = [round(100 * (over(results, arm, 'base', lambda r: x <= r['place'] < x + 5)['ratio'] - 1), 1) for x in (0, 5, 10, 15, 20)] if arm != 'base' else ''
    print(f"{arm:16} over today {say(over(results, arm, 'today'))}" + (f" | over base {say(over(results, arm, 'base'))} by requests {bins}" if arm != 'base' else ''))
if times: print('learning after a request: median %.1f s' % np.median(times))

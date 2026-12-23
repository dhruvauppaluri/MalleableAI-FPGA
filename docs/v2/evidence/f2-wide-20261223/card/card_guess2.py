# Guesses for the eight unseen card prompts on the card's own (integer) text, settings from validation text at host time 0.
import glob, json, sys, numpy as np, torch
sys.path.insert(0, '.')
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from optimizer.serving.draft import Guesser
from optimizer.serving.draft_train import SHAPES
from optimizer.serving.draft_study import CARD
from optimizer.serving.guess import LONGEST
S = 'build/draft/'
seen = {tuple(r['prompt']) for f in ('texts.json', 'more.json') for r in json.load(open(S + f))}
rows = json.load(open(S + 'card/new_picked.json')); C = json.load(open(S + 'draft/chosen-0.json')); assert C['host'] == 0 and C['cost'] == CARD
with safe_open(glob.glob(sys.argv[1] + '/*.safetensors')[0], 'pt') as f: e = f.get_tensor('model.embed_tokens.weight').float()
e = e / e.std(); m = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float16).to('mps').eval()
def copy(known, least):
    for k in range(min(LONGEST, len(known) - 1), least - 1, -1):
        for a in range(len(known) - k - 1, -1, -1):
            if known[a:a + k] == known[-k:]: return known[a + k]
nets = {}
for name in ('head-0', 'gru-0', 'ssm-0'):
    s = torch.load(S + f'draft/{name}.pt', weights_only=True); net = Guesser(s['kind'], e[s['short']], *SHAPES[s['kind']]); net.load_state_dict(s['state']); nets[name] = (net.eval(), s)
out, tot = {}, {}
for task, r in rows.items():
    p, picked = r['prompt'], r['picked']; o = picked[len(p) - 1:]; assert tuple(p) not in seen
    text = p + o; n = len(picked) - len(p)          # position q processes text[q] and picks text[q+1]
    with torch.no_grad(): h = m.model(input_ids=torch.tensor([text[:-1]]).to('mps')).last_hidden_state[0, len(p) - 1:].float().cpu()
    plans = {'never': [None] * n, 'copy': [copy(text[:len(p) + 1 + t], C['policies']['head-0 copy']['match']) for t in range(n)]}
    for name, (net, s) in nets.items():
        c = C['policies'][name + ' both']
        with torch.no_grad(): pr, a = net(h[None, :n] / s['scale'], e[text[len(p):len(p) + n]][None]).softmax(-1).max(-1)
        g = []
        for t in range(n):      # after text[len(p)+t] is known, guess text[len(p)+t+1]
            ctx = len(p) + t; bar = (CARD['pair0'] + CARD['pair1'] * ctx) / (CARD['single0'] + CARD['single1'] * ctx) - 1 + c['margin']
            g.append(int(s['short'][int(a[0, t])]) if float(pr[0, t]) >= bar else copy(text[:ctx + 1], c['match']))
        plans[name] = g
    out[task] = plans
    for name, g in plans.items():
        t = right = wrong = 0; ms = 0.0
        while t < n:
            ctx = len(p) + t; use = g[t] if t + 1 < n else None
            single, pair = CARD['single0'] + CARD['single1'] * ctx, CARD['pair0'] + CARD['pair1'] * ctx
            if use is None: ms += single; t += 1
            elif use == text[ctx + 1]: ms += pair; t += 2; right += 1
            else: ms += pair; t += 1; wrong += 1
        x = tot.setdefault(name, [0, 0.0]); x[0] += n; x[1] += ms
        print(f'{task:14s} {name:7s} right {right:3d} wrong {wrong:2d} expected {1000 * n / ms:6.1f} tokens/s')
for k, (n, ms) in tot.items(): print('all', k, '%.1f' % (1000 * n / ms))
json.dump(out, open(S + 'card/new_guesses.json', 'w'))

"""Six people who use the AI through a day and change subject without warning, from development data only. BUILD in the environment.

  day.py OUT_DIR   writes texts.json (prompt of every request) and day.json (order, kind, tokens to generate)
"""
import json, os, sys
from pathlib import Path
import numpy as np
W, out = Path(os.environ['BUILD'])/'workload-guessers', Path(sys.argv[1])
dev = json.load(open(W/'users/dev.json')); users = {}
for r in dev: users.setdefault(r['user'], []).append(r)
wide = {n: [r for r in json.load(open(W/f'data/{n}.json')) if r['part'] == 'dev'] for n in ('german', 'maths', 'json', 'documents', 'questions', 'chinese')}
draw = np.random.default_rng(20261229)
# own: the next requests of one simulated user, in that user's order. Everything else interrupts.
people = [('coder', 'own own own own spanish spanish own own german maths own own'), ('coder', 'own own documents own own own questions questions german german own own'),
          ('chatter', 'own own spanish spanish spanish own own maths questions own own json'), ('chatter', 'own german own own own documents documents own chinese own own own'),
          ('researcher', 'own own own documents own own spanish spanish own own questions own'), ('researcher', 'own own json json own own own own german own maths own')]
texts, day, taken = {}, [], set()
spare = {k: [r for rs in users.values() for r in rs if r['kind'] == k] for k in ('spanish',)}
for p, (main, plan) in enumerate(people):
    mine = [rs for u, rs in users.items() if rs[0]['main'] == main and u not in taken]; user = mine[int(draw.integers(len(mine)))]; taken.add(user[0]['user'])
    own = iter([r for r in user if r['kind'] == main])
    kinds = plan.split()
    for k, kind in enumerate(kinds):
        pool = spare.get(kind) or wide.get(kind); r = next(own) if kind == 'own' else pool.pop(int(draw.integers(len(pool))))
        name = f'day{p}-{k:02}'; count = min(200, len(r['output']) - 1); texts[name] = dict(prompt=r['prompt'])
        now, before = (main if x == 'own' else x for x in (kind, kinds[max(k - 1, 0)]))
        day.append(dict(name=name, person=p, place=k, main=main, kind=now, switched=now != before, prompt=len(r['prompt']), tokens=count))
json.dump(texts, open(out/'texts.json', 'w')); json.dump(day, open(out/'day.json', 'w'))
print(len(day), 'requests,', sum(d['tokens'] for d in day), 'tokens to generate,', sum(d['prompt'] + d['tokens'] for d in day), 'positions,', sum(d['switched'] for d in day), 'switches; longest prompt', max(d['prompt'] for d in day))

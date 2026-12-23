# Run a prepared program with explicit turns on the card (or a simulator) and keep every turn's time.
# args: RUN OUT.json REPEAT card PCI | sim BINARY
import json, pickle, sys
from dataclasses import replace
from compiler.f2_card import Card
from tools.f2.run_card import run_once
run, out, repeat, where, target = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
w = pickle.load(open(run, 'rb')); p = replace(w['program'], memory=memoryview(w['program'].memory).cast('I'))      # our own file
if where == 'card':
    from compiler.f2_card import PciWindows
    W = PciWindows(target)
else:
    from sim.f2_cosim import SimulatedWindows
    W = SimulatedWindows(target, '+stall=0')
rows, words = [], 0
try:
    with Card(W, timeout=10 if where == 'card' else 100) as card:
        assert card.stream_bytes == w['stream_bytes'], (card.stream_bytes, w['stream_bytes'])
        for _ in range(repeat):
            r = run_once(card, p, 600)
            bad = [k for k, v in r.observations.items() if v != w['expected'][k]]
            if bad: raise SystemExit(f'FAIL: {len(bad)} results differ, first {bad[:3]}')
            words += sum(map(len, r.observations.values())); rows.append([int(c) for c in r.cycles])
finally: W.close()
assert all(len(r) == len(w['turns']) for r in rows), (len(rows[0]), len(w['turns']))
json.dump(dict(where=where, source=w['source'], turns=w['turns'], kinds=w.get('kinds'), prompt_lengths=[len(q) for q in w['prompt']] if isinstance(w['prompt'][0], list) else [len(w['prompt'])],
               decode_steps=w['decode_steps'], checked_words=words, cycles=rows), open(out, 'w'))
total = [sum(r) for r in rows]; print('PASS', where, w['source'], words, 'words equal', 'turns', len(rows[0]), 'total ms', [round(t / 250e3, 2) for t in total])
if w.get('kinds'):
    n = len(w['kinds']); d = [sum(r[-n:]) / 250e6 for r in rows]; print('decode tokens/s', [round(w['decode_steps'] / x, 1) for x in d], 'turn ms by kind (plain, wrong, right)', [round(sum(c for r in rows for c, k in zip(r[-n:], w['kinds']) if k == q) / max(1, len(rows) * w['kinds'].count(q)) / 250e3, 3) for q in (0, 1, 2)])

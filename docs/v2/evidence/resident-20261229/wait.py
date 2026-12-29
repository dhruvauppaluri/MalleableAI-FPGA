"""How long the card waits between two steps, on its own clock, and what the host does then."""
import json, statistics as s, sys, time
from pathlib import Path
from types import SimpleNamespace
from compiler import f2_card
from compiler.copied_guess import CopiedGuess
from tools.f2.resident_run import Session, STOP
HOME = Path('/home/ubuntu'); H = HOME / 'ram/res'
args = SimpleNamespace(program=H/'new-plain.run', card='0000:34:00.0', checkpoint=HOME/'models/Qwen3-0.6B', rows=H/'rows.npz', rule=H/'step-rule.json', repeat=1)
people = json.loads((H/'people.json').read_text())[:3]
gaps, parts, sizes = [], {}, []
Card = f2_card.Card
def timed(name):
    f = getattr(Card, name)
    def g(self, *a, **k):
        t = time.perf_counter()
        try: return f(self, *a, **k)
        finally: parts.setdefault(name, []).append(time.perf_counter() - t)
    setattr(Card, name, g)
old = Card._extend
def extend(self, p, *a, **k):
    at = len(self._stamps) if self._unchecked is None else self._unchecked[0]
    old(self, p, *a, **k); last = self._stamps[at - 1] if at else None
    r = self.windows.register_read
    # DOORBELL holds the first or the last publish; the first one is what ends the wait
    if last is not None: gaps.append(self._first - last); sizes.append(len(b''.join(p)) // f2_card.SLOT_BYTES)
Card._extend = extend
pub = Card._publish
def publish(self, most=None, **k):
    before = self._producer
    pub(self, most, **k)
    if most: 
        r = self.windows.register_read; self._first = r(f2_card.DOORBELL) | r(f2_card.DOORBELL + 4) << 32
Card._publish = publish
timed('_store'); timed('_extend')
with Session(args) as session:
    R = session.resident; total = 0
    for p in people:
        for c in p['chats']:
            R.forget(); prompt = c['turns'][0]
            gaps_before = len(gaps)
            got = R.ask(prompt, 160, copied=CopiedGuess(prompt), rule=session.rule, stop=STOP); total += sum(got.step_cycles)
            steps = gaps[-len(got.kinds):]; print(len(steps), 'steps, wait', round(s.mean(steps)), 'cycles,', round(100 * sum(steps) / sum(got.step_cycles), 2), '%', 'max', max(steps))
print('median wait', s.median(gaps), 'commands a step', s.median(sizes)); print({k: (len(v), round(1e6 * s.median(v), 1)) for k, v in parts.items()})

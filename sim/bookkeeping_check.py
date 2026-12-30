"""The driver's cache bookkeeping against every outcome of the guesses, without a card or a model.

  python -m sim.bookkeeping_check [--tokens 4] [--requests 3]

The real driver (compiler/resident.py, Card._steps_of_three) and the real compiled commands run on a symbolic cache. An entry is the
text it was computed from. A lane's result is right only if the entries it reads are those of its own text, each exactly once. What a
lane sees is as in ADR-0027: lane B also the entry that lane A writes in the same step, lane C those of both in a chain and only that
of lane A in a fork. Every step takes all seven outcomes: a chain with none, one or both guesses right, a fork with B, C, both or none
right. After each different state of the cache, requests follow that leave the text at every place.
"""
import argparse
from functools import cache
from itertools import product
import struct
from types import SimpleNamespace

from compiler.f2_card import SLOT_BYTES, Card
from compiler.resident import Resident

ATTEND, APPEND = 17, 18
OUTCOMES = [('chain', a, b) for a, b in ((0, 0), (1, 0), (1, 1))] + [('fork', a, b) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]
RIGHT, WRONG = 1 << 20, 1 << 21


@cache
def follow(text):
    """The token that greedy decoding picks after `text`: any fixed function of it will do."""
    return hash(('next', *text)) % RIGHT


class Same:
    """The word list: every number stands for itself."""
    def __getitem__(self, word):
        return word


class SymbolicCard:
    """Runs the parts of a resident program on texts in place of numbers."""
    _steps_of_three = Card._steps_of_three

    def __init__(self, layers):
        self.layers, self._state, self._stamps, self._start = layers, 'ready', [], 0
        self.memory, self.cache, self.script, self.row = {}, {}, iter(()), None
        self.windows = SimpleNamespace(memory_read=lambda address, size: struct.pack('<32I', *self.row, *[0] * 11))
        self.lanes, self.steps, self.known = None, 0, {}

    def load(self, program):
        self.live = program.live

    def execute(self):
        self._state = 'running'

    def poll(self, later=False):
        return True

    def _clock(self):
        return 0

    def _check_last(self):
        pass

    def _store(self, address, data):
        for i, (token,) in enumerate(struct.iter_unpack('<I', data)):
            self.memory[address // 4 + i] = token

    def _extend(self, parts, syncs=None, stamp=False):
        for part in parts:
            if isinstance(part[-1], str):                  # the start of a step: which guesses go to lanes B and C
                lane, *names = part
                at = {'guess': self.row[3 + 3 * lane], 'other': self.row[4 + 3 * lane], 'ahead': self.row[12 + 3 * lane]}
                self.lanes = [self.row[lane], *(at[name] for name in names)]
            else:
                self.run(*part)
                self._stamps.append(len(self._stamps))

    def places(self, code):
        """The places that the commands of a part write, one a lane, after checks that all layers do the same."""
        if code not in self.known:
            words = [int.from_bytes(code[i:i + 16], 'little') for i in range(0, len(code), SLOT_BYTES)]
            places = [w >> 24 & 0xffffff for w in words if w & 255 == APPEND and w >> 16 & 255 == 0]
            layers = [w >> 16 & 255 for w in words if w & 255 == APPEND]
            reads = [(w >> 16 & 255, w >> 80 & 0xffffff) for w in words if w & 255 == ATTEND]
            assert layers == [layer for layer in range(self.layers) for _ in places], 'a layer writes other places'
            assert {layer for layer, _ in reads} == set(range(self.layers)) and {n for _, n in reads} == {places[-1] + 1}, 'a layer reads other places'
            self.known[code] = places
        return self.known[code]

    def run(self, name, position, code):
        places = self.places(code)
        step = not isinstance(name, str)
        kind = name[0] if step else 'chain'
        at = [position, position + 1, position + 1 + (kind == 'chain')][:len(places)]
        tokens = self.lanes if step else [self.memory[self.live.tokens + p] for p in at]
        # The entries of before that every lane reads. With a free place before the last kept one, that one lies a place further.
        old = [self.cache.get(place) for place in range(position + (step and name[1])) if place not in places]
        results = []
        for lane, (p, token) in enumerate(zip(at, tokens)):
            seen = list(old)
            if lane:
                seen.append(results[0])
            if lane == 2 and kind == 'chain':
                seen.append(results[1])
            before = max((s for s in seen if s), key=len, default=())
            right = len(seen) == p and all(seen) and sorted(map(len, seen)) == list(range(1, p + 1)) and all(before[:len(s)] == s for s in seen)
            results.append((*before, token) if right else None)
        for place, result in zip(places, results):
            self.cache[place] = result
        if step or name == 'last':
            self.look(results)
            self.steps += step

    def look(self, results):
        """What the lanes report: the token after each, and guesses that are right or wrong as the script says."""
        kind, second, third = next(self.script, ('chain', 0, 0))
        row = [0] * 21
        for lane, text in enumerate(results):
            if text is None:                               # not a right prefix, so what it reports must never matter
                row[lane], row[3 + 3 * lane:6 + 3 * lane] = WRONG + 7, (WRONG + 8, WRONG + 9, 0)
                continue
            token = follow(text)
            after = follow((*text, token))
            row[lane] = token
            row[3 + 3 * lane] = after if second else WRONG + 1
            row[4 + 3 * lane] = after if third else WRONG + 2
            row[5 + 3 * lane] = self.live.lead if kind == 'chain' else 0
            row[12 + 3 * lane] = follow((*text, token, after)) if third else WRONG + 3
        self.row = row


def session(program, layers):
    """A Resident on a symbolic card. The class is the real one; only what it sends is labelled."""
    real = program.live
    resident = object.__new__(Resident)
    card = SymbolicCard(layers)
    live = SimpleNamespace(tokens=real.tokens, capacity=real.capacity, vocab=1 << 22, words=Same(), lead=max(real.lead, 1), outcome=real.outcome,
                           records=real.records, record_words=real.record_words, spare=real.spare,
                           part=cache(lambda name, position: (name, position, real.part(name, position))))
    live.prompt = lambda first, stop: type(real).prompt(live, first, stop)
    live.reads = lambda first, stop: type(real).reads(live, first, stop)
    card.live = live
    resident.card, resident.rows, resident.timeout, resident._ready = card, None, 60.0, True
    resident._held, resident._loose = [], []
    resident.program = SimpleNamespace(live=live, memory=None)
    resident._starts = {key: key for key in real.starts}
    return resident


def snapshot(resident):
    return dict(resident.card.cache), list(resident._held), list(resident._loose)


def restore(resident, state):
    cache, held, loose = state
    resident.card.cache, resident._held, resident._loose = dict(cache), list(held), list(loose)


def shape(state):
    """The state up to the choice of tokens."""
    cache, held, loose = state
    entry = lambda place: len(cache[place]) if cache.get(place) and list(cache[place]) == held[:len(cache[place])] else None
    return tuple(entry(place) for place in range(len(held))), tuple(sorted(set(loose)))


def main(program, layers, tokens, requests, longest=4):
    resident = session(program, layers)
    states, seen, runs, steps, fresh = {shape(snapshot(resident)): snapshot(resident)}, set(), 0, 0, 0
    for turn in range(requests):
        found = {}
        for state in states.values():
            held = state[1]
            for place, more in product(range(len(held) + 1), range(1, longest + 1)):
                fresh += 1
                prompt = held[:place] + [WRONG + 100 + 10 * fresh % 100000 + i for i in range(more)]
                used = set()
                for script in product(OUTCOMES, repeat=tokens):
                    if any(script[:n] in used for n in range(1, tokens + 1)):
                        continue                           # these outcomes were not looked at
                    restore(resident, state)
                    card = resident.card
                    card.script, before = iter(script), card.steps
                    got = resident.ask(prompt, tokens)
                    wanted = list(prompt)
                    for _ in got.text:
                        wanted.append(follow(tuple(wanted)))
                    if got.text != wanted[len(prompt):]:
                        raise SystemExit(f'FAIL: {got.text} after {prompt}, expected {wanted[len(prompt):]}, outcomes {script}')
                    used.add(script[:card.steps - before])
                    runs, steps = runs + 1, steps + card.steps - before
                    after = snapshot(resident)
                    if shape(after) not in seen:
                        seen.add(shape(after))
                        found[shape(after)] = after
        print(f'request {turn + 1}: {len(states)} states before it, {len(found)} new ones after it, {runs:,} requests, {steps:,} steps', flush=True)
        states = found
    print(f'PASS: {runs:,} requests, {steps:,} steps, {len(seen)} states of the cache: every token right')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokens', type=int, default=4)
    parser.add_argument('--requests', type=int, default=2)
    parser.add_argument('--longest', type=int, default=4)
    args = parser.parse_args()
    from sim.resident_check import build
    main(build(0)[5], 2, args.tokens, args.requests, args.longest)

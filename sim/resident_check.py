"""One resident program (ADR-0028) serving several requests on the simulated F2 design, by the real card driver.

  python -m sim.resident_check SIMULATOR CASE [+plusargs]

CASE is one of 64 to 127 of sim/live_guess_check.py, or 200 to 207 for a guesser whose word list changes while the card reads. The requests, without a load between them: a new one, its text going on (the cache is
kept), one that is read while it is typed, a shorter and a longer other one, the first again, one that leaves it in the middle, one that is stopped, and one that fills the cache. Every text
must be that of plain greedy decoding, every step as the reference guessers say, and every place of the cache equal to the reference.
"""
import sys

import numpy as np

from compiler.copied_guess import CopiedGuess
from compiler.f2_card import Card, CardError
from compiler.guesser_list import relist
from compiler.resident import Resident
from compiler.scaled_decoder import compile_scaled_decoder
from sim.f2_cosim import SimulatedWindows
from sim.scaled_decoder_fixture import apply_rings
from tests.test_guesser_list import example
from tests.test_live_guesses import CASES, CONFIG, expected_three, random_rule, workload

CAPACITY = 64


def build_lists(case):
    """The same with 600 of 1,024 words in the list, and the rows of all of them."""
    spec, weights, rows, build, first, second = example()
    program = compile_scaled_decoder(spec, weights, (0,), CAPACITY - 1, CONFIG, stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=6, sides=3,
                                     batched=True, guesser=build(first), resident=True)
    return (20, 21, 3), 8, spec, weights, build(first), program, rows, (first, second)


def build(case, **more):
    prompt, tokens, words, kv_heads = CASES[case % len(CASES)]
    two_stage, middles, spans = case % 16 >= 8, (1,) if case % 32 >= 16 else (), case % 64 >= 32
    options = {**(dict(head_dim=128, n_heads=4) if spans else {}), **(dict(vocab=640, two_stage=True) if two_stage else {})}
    spec, weights, guesser = workload(prompt, tokens + 3, 20 * words if two_stage else words, kv_heads * (1 + spans), middles=middles, three=True, **options)
    program = compile_scaled_decoder(spec, weights, (0,), CAPACITY - 1, CONFIG, **{**dict(
        stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=6, sides=3, batched=True, guesser=guesser,
        joined=spans, spans=spans, resident=True), **more})
    return prompt, tokens, spec, weights, guesser, program, None, None


def main(simulator, case, *arguments):
    case = int(case)
    prompt, tokens, spec, weights, guesser, program, rows_of, lists = build_lists(case) if case >= 200 else build(case)
    copying, draw, vocab = case % 8 >= 4, np.random.default_rng(case), spec['vocab']
    windows = SimulatedWindows(simulator, *(arguments or ('+stall=0',)))
    notes = []

    def another_list():
        """The deployed list, another, or one with a third of its places changed."""
        if draw.random() < 0.3:
            return lists[draw.integers(2)]
        words, spare = list(lists[0]), sorted(set(range(vocab)) - set(lists[0]))
        for place, word in zip(draw.permutation(len(words))[:200], draw.permutation(spare)[:200]):
            words[place] = int(word)
        return words

    def type_in(before, typed, tail):
        """Read a text while it is typed: after every few tokens as if it ended there."""
        for end in [*range(1, len(typed), 3), len(typed)]:
            while not resident.read([*before, *typed[:end], *tail][:-1], None if lists is None else another_list()):
                pass

    def ask(name, text, count, rule=None):
        copies = [CopiedGuess(text) if copying else None for _ in range(2)]
        words = None if lists is None else another_list()
        got = resident.ask(text, count, copied=(lambda: copies[0]) if copying else None, rule=rule, words=words)
        now = guesser if lists is None else relist(guesser, words, rows_of)
        wanted, kinds, model, _ = expected_three(spec, weights, now, text, count, copies[1], rule)
        both = min(len(got.text), len(wanted))
        if got.kinds != kinds or got.text[:both] != wanted[:both] or both <= count:
            raise SystemExit(f'FAIL: {name}: {got.text} by {got.kinds}, expected {wanted} by {kinds}')
        held = resident._held                      # what the driver believes of the cache, against the reference
        if held != (list(text) + wanted)[:len(held)] or len(held) < kinds[-1][0]:
            raise SystemExit(f'FAIL: {name}: the cache holds {len(held)} tokens')
        # A place is loose with the one before it: the two hold each other's position.
        order = list(range(len(held)))
        for place in resident._loose:
            if place < len(held):
                order[place - 1], order[place] = order[place], order[place - 1]
        rows = [[np.zeros((CAPACITY, *np.shape(part)[1:]), np.asarray(part).dtype) for part in layer] for layer in model.cache]
        used = [[np.zeros_like(part) for part in layer] for layer in rows]
        for layer, mine, marks in zip(model.cache, rows, used):
            for part, to, mark in zip(layer, mine, marks):
                to[:len(held)], mark[:len(held)] = np.asarray(part)[order], 1
        wanted_words, mask_words = (apply_rings(({}, model.windows, x), program.observations, spec) for x in (rows, used))
        for part, values in wanted_words.items():
            start, size = program.observations[part]
            data, mask = np.frombuffer(windows.memory_read(4 * start, 4 * size), '<u4'), np.array(mask_words[part]) != 0
            if not np.array_equal(data[mask], np.array(values, dtype=np.uint32)[mask]):
                raise SystemExit(f'FAIL: {name}: {part} differs')
        notes.append(f'{name} {len(text)}+{len(got.text) - 1} (kept {got.kept}, {len(kinds)} steps)')
        return got

    try:
        with Card(windows, timeout=120) as card:
            resident, loads = Resident(card, program, rows_of), []
            store = card.load
            card.load = lambda *a: loads.append(1) or store(*a)
            other = lambda n: draw.integers(vocab, size=n).tolist()
            first = ask('new', list(prompt), tokens)
            talk = list(prompt) + first.text + other(4)
            second = ask('goes on', talk, 7)
            if second.kept < len(prompt) + len(first.text) - 4:
                raise SystemExit(f'FAIL: only {second.kept} tokens were kept')
            typed, tail = other(5), other(3)
            type_in(talk, typed, tail)
            quick = ask('typed', talk + typed + tail, 4)
            type_in(talk, typed[:2] + other(2), tail)                              # and then something else is sent
            changed = ask('typed otherwise', talk + typed + tail[:1], 4)
            if quick.kept != len(talk) + 7 or not len(talk) <= changed.kept <= len(talk) + 5:
                raise SystemExit(f'FAIL: {quick.kept} and {changed.kept} tokens were read ahead')
            ask('one token', other(1), 3)
            ask('longer', other(17), 6, random_rule(guesser, case))
            start = list(prompt) + first.text
            ask('first again', start, 5)
            left = ask('left halfway', start[:len(start) // 2] + other(5), 5)
            if not 0 < left.kept <= len(start) // 2:
                raise SystemExit(f'FAIL: {left.kept} tokens were kept')
            # Without guesses: the same text, and a cache the next request can go on from.
            slow, _ = resident.plain(start, 5)
            if slow != expected_three(spec, weights, guesser, start, 5, None)[0][:6]:
                raise SystemExit(f'FAIL: without guesses {slow}')
            ask('after plain', start + slow + other(1), 3)
            resident.forget()
            ask('and back', start, 5)
            # A stop token ends the answer early, and what was run beyond it does no harm.
            wanted = expected_three(spec, weights, guesser, start, 6, None)[0]
            early = resident.ask(start, 6, stop=(wanted[2],))
            if early.text != wanted[:len(early.text)] or wanted[2] not in early.text[-3:]:
                raise SystemExit(f'FAIL: {early.text} for the start of {wanted}, stopping at {wanted[2]}')
            ask('after a stop', start + wanted[:3] + other(2), 4)
            for wrong in (([], 3), ([vocab], 3), ([-1], 3), (other(5), 0), (other(CAPACITY - 4), 3)):
                try:
                    resident.ask(*wrong)
                except ValueError:
                    continue
                raise SystemExit(f'FAIL: {wrong} was accepted')
            ask('full', other(CAPACITY - 2 - 8), 8)
            if loads:
                raise SystemExit('FAIL: the program was loaded again')
            if case % 2 == 0:                      # given up halfway: refuses to go on until it is loaded again
                resident.timeout = 0
                try:
                    resident.ask(other(30), 3)
                    raise SystemExit('FAIL: a run without time ended well')
                except CardError:
                    pass
                resident.timeout = 60
                try:
                    resident.ask(other(3), 3)
                    raise SystemExit('FAIL: went on after an error')
                except RuntimeError as error:
                    if 'load the program again' not in str(error):
                        raise
                resident.load()
                ask('after an error', list(prompt), 4)
    finally:
        code = windows.close()
    if code:
        raise SystemExit(f'simulation exit {code}')
    print(f'PASS: resident program, case {case}: {", ".join(notes)}; every cache place equal, loaded {"again only after an error" if case % 2 == 0 else "once"}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])

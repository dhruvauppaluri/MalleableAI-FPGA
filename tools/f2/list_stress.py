"""Try to break the word list on the card. Guesses may change the speed, never a word: every run must equal the exact reference.

  python -m tools.f2.list_stress OUT.json CARD ROWS.npz LISTS.json PROGRAM.run... --checkpoint DIR [--swaps 60]

LISTS is {name: list of a user}. The programs carry the deployed list and are loaded once each; from then on lists are changed in the card's
memory in place, between two runs, without loading anything again. For each program:
  deployed, own     the deployed list, and the list that follows the user (or the prompt, for a text of nobody)
  others            the lists of other users
  sabotaged         every word of the answer taken out of the list
  garbage           random bytes for every row of both guessers, then the right rows again
  whiplash          SWAPS changes in a row among all lists, a run after each; then the guessers' memory is read back and compared
  pulled plug       a change of list stopped half way, and a run stopped in the middle; the driver starts afresh, writes the list again and runs
"""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import pickle
import random
import time

import numpy as np

from compiler.copied_guess import CopiedGuess
from compiler.f2_card import CLOCK_HZ, Card, CardError, PciWindows
from compiler.guesser_list import BEAT, BLOCK, GROUP, ListRows, apply, follow, patch


class Resident(Card):
    """A card whose program is in its memory already."""
    resident = False

    def _store(self, address, data):
        if address == 0 and self.resident:             # the program image; the command ring and the lists are written as always
            return
        super()._store(address, data)


class Garbage:
    """Rows of random bytes with the scales of the right ones."""

    def __init__(self, rows, seed):
        self.rows, self.draw = rows, np.random.default_rng(seed)

    def __call__(self, ids):
        return [(self.draw.integers(-127, 128, part.shape, dtype=np.int8), scales) for part, scales in self.rows(ids)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('card')
    parser.add_argument('rows', type=Path)
    parser.add_argument('lists', type=Path)
    parser.add_argument('programs', type=Path, nargs='+')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--swaps', type=int, default=60)
    args = parser.parse_args()
    rows, lists, draw, report = ListRows.load(args.rows, args.checkpoint).prepare(), json.loads(args.lists.read_text()), random.Random(7), []
    windows = PciWindows(args.card)

    def play(card, state, words, kind, using=rows, every=False):
        """Change the list in place and run; the text must be the reference's."""
        program = state['program']
        if every:                                      # write every place, also those whose word stays
            now = program.live.words
            other = tuple(np.roll(now, 1).tolist())
            new, writes = patch(replace(program, live=replace(program.live, words=other)), words, using)
        else:
            new, writes = patch(program, words, using)
        card.reset()
        start = time.perf_counter()
        for address, data in writes:
            card._store(address, data)
        spent = time.perf_counter() - start
        apply(state['image'], writes)
        state['program'] = replace(new, memory=program.memory)
        run(card, state, kind, 1000 * spent, sum(len(d) for _, d in writes))

    def run(card, state, kind, write_ms=0.0, size=0):
        work, program = state['work'], state['program']
        text, kinds, cycles = card.generate(program, len(work['text']) - 1, copied=CopiedGuess(work['prompt']))
        if text[:len(work['text'])] != work['text']:
            raise SystemExit(f"FAIL: {work['source']}, {kind}: a word differs from the reference")
        steps = cycles[program.prefill_syncs:]
        report.append(dict(text=work['source'], kind=kind, tokens=len(text) - 1, steps=len(steps), cycles=sum(steps), slowest=max(steps), write_ms=write_ms, bytes=size))

    def fresh():
        card = Resident(windows)
        card.resident = True
        return card

    try:
        for path in args.programs:
            work = pickle.loads(path.read_bytes())     # our own file
            image = bytearray(work['program'].memory)
            state = dict(work=work, image=image, program=replace(work['program'], memory=memoryview(image).cast('I')))
            name, deployed, answer = work['source'], list(work['program'].live.words), set(work['text'])
            own = lists.get(name) or follow(deployed, work['prompt'])
            gc.collect()
            gc.disable()
            card = Resident(windows)
            run(card, state, 'deployed')
            card.resident = True
            play(card, state, own, 'own')
            for other in draw.sample([k for k in lists if k != name], 5):
                play(card, state, lists[other], 'others')
            unused = iter(w for w in range(1000, 100000) if w not in answer and w not in set(deployed))
            play(card, state, [next(unused) if w in answer else w for w in deployed], 'sabotaged')
            play(card, state, deployed, 'garbage', Garbage(rows, 1), every=True)
            play(card, state, deployed, 'after garbage', every=True)
            for turn in range(args.swaps):
                play(card, state, lists[draw.choice(list(lists))], 'whiplash')
            play(card, state, own, 'own again')
            # Everything the lists touch, read back and compared with the host's copy.
            live, checked = state['program'].live, 0
            spans = [(base // BLOCK * BLOCK, (GROUP + 1) * BEAT * -(-len(own) // GROUP) + BLOCK) for base in live.lists]
            spans.append((4 * live.spare - 4 * live.record_words * len(own), 4 * live.record_words * len(own)))
            for start, size in spans:
                for a in range(start, start + size, 1 << 16):
                    b = min(a + (1 << 16), start + size)
                    if windows.memory_read(a, b - a) != bytes(image[a:b]):
                        raise SystemExit(f'FAIL: {name}: the memory at {a:#x} differs after {args.swaps} changes')
                    checked += b - a
            report.append(dict(text=name, kind='read back', bytes=checked))
            # The plug: half of a change of list, then a run cut off, each time a new driver.
            for other in draw.sample([k for k in lists if k != name], 3):
                _, writes = patch(state['program'], lists[other], rows)
                card.reset()
                for address, data in writes[:len(writes) // 2]:
                    card._store(address, data)
                card = fresh()
                play(card, state, lists[other], 'after half a change')
                card.load(state['program'])
                card.execute()
                time.sleep(draw.random() * 0.02)
                card.reset()
                card = fresh()
                run(card, state, 'after a cut run')
            play(card, state, own, 'own at the end')
            card.close()
            gc.enable()
            mine = [r for r in report if r['text'] == name and 'tokens' in r]
            def speed(kind):
                chosen = [r for r in mine if r['kind'] == kind]
                return sum(r['tokens'] for r in chosen) * CLOCK_HZ / sum(r['cycles'] for r in chosen)
            print(f'PASS {name}: {len(mine)} runs, {sum(r["tokens"] for r in mine)} tokens equal, {checked / 1e6:.0f} MB read back equal; tokens/s: '
                  + ', '.join(f'{k} {speed(k):.0f}' for k in ('deployed', 'own', 'others', 'sabotaged', 'garbage', 'after garbage', 'whiplash', 'own at the end')), flush=True)
            args.output.write_text(json.dumps(report) + '\n')
    except CardError as error:
        raise SystemExit(f'FAIL: {error}')
    finally:
        windows.close()


if __name__ == '__main__':
    main()

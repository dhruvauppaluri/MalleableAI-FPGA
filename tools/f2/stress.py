"""Run live programs (ADR-0023) on the card again and again, with good, perfect, wrong and random guesses.

  python -m tools.f2.stress OUT.json CARD PROGRAM.run... [--seconds 60] [--modes normal,perfect,wrong,random]

Every generated token of every run must equal the reference; the first difference stops the test. Runs of one program follow each
other without loading its memory again, so anything one run leaves behind would show in the next. ``perfect`` hands the card the
right guess every time (the most this design can reach), ``wrong`` never does (the least), ``random`` hands it words
drawn at random or no guess of the host's at all.
"""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import pickle
import random
import time

from compiler.copied_guess import CopiedGuess
from compiler.f2_card import CLOCK_HZ, Card, CardError, PciWindows


class Given(CopiedGuess):
    """Guesses of the host that always replace those of the network."""
    better = True

    def __init__(self, prompt, text, mode, words, draw):
        self.whole, self.mode, self.words, self.draw = prompt + text, mode, words, draw
        super().__init__(prompt)

    def add(self, token):
        self.text.append(token)

    def find(self, *then):                         # `then`: tokens taken to follow (three lanes, ADR-0027)
        place = len(self.text) + len(then)
        right = self.whole[place] if place < len(self.whole) else None
        if self.mode == 'perfect':
            return right
        guess = self.draw.choice(self.words)
        if self.mode == 'wrong':
            return guess if guess != right else self.words[(self.words.index(guess) + 1) % len(self.words)]
        return guess if self.draw.random() < 0.5 else None


class Kept(Card):
    """A card that does not load the same memory twice."""
    kept = None

    def _store(self, address, data):
        if address == 0 and self.kept is not None and self.kept == id(self.wanted):
            return
        super()._store(address, data)
        if address == 0:
            self.kept = id(self.wanted)

    def load(self, program):
        self.wanted = program
        super().load(program)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('card')
    parser.add_argument('programs', type=Path, nargs='+')
    parser.add_argument('--seconds', type=float, default=60, help='for each mode')
    parser.add_argument('--modes', default='normal,perfect,wrong,random')
    parser.add_argument('--block', type=float, default=8, help='seconds on one program before the next')
    args = parser.parse_args()
    works = []
    for path in args.programs:                     # our own files: never load one from elsewhere
        work = pickle.loads(path.read_bytes())
        work['program'] = replace(work['program'], memory=memoryview(work['program'].memory).cast('I'))
        works.append(work)
    draw, report = random.Random(1), {}
    windows = PciWindows(args.card)
    try:
        with Kept(windows, timeout=10) as card:
            gc.collect()
            gc.freeze()
            gc.disable()
            for mode in args.modes.split(','):
                total, start, turn = {}, time.time(), 0
                while time.time() - start < args.seconds:
                    work = works[turn % len(works)]
                    turn += 1
                    program, count, block = work['program'], len(work['text']) - 1, time.time()
                    mine = total.setdefault(work['source'], dict(runs=0, tokens=0, cycles=0, steps=0, right=0, slowest=0, rates=[]))
                    while time.time() - block < args.block and time.time() - start < args.seconds:
                        copied = CopiedGuess(work['prompt']) if mode == 'normal' else Given(work['prompt'], work['text'], mode, list(program.live.words), draw)
                        text, kinds, cycles = card.generate(program, count, copied=copied)
                        if text[:count + 1] != work['text']:
                            where = next(i for i, (a, b) in enumerate(zip(text, work['text'])) if a != b)
                            raise SystemExit(f'FAIL: {mode}, {work["source"]}, run {mine["runs"]}: token {where} differs')
                        steps = cycles[program.prefill_syncs:]
                        mine['runs'] += 1
                        mine['tokens'] += len(text) - 1
                        mine['cycles'] += sum(steps)
                        mine['steps'] += len(steps)
                        mine['right'] += sum(kind[1] - 1 if len(kind) > 3 else kind[1] for kind in kinds)
                        mine['slowest'] = max(mine['slowest'], *steps)
                        mine['rates'].append(round((len(text) - 1) / sum(steps) * CLOCK_HZ, 2))
                    gc.collect()
                for mine in total.values():
                    rates = mine.pop('rates')
                    mine.update(tokens_per_second=mine['tokens'] / mine['cycles'] * CLOCK_HZ, slowest_run=min(rates), fastest_run=max(rates))
                tokens = sum(m['tokens'] for m in total.values())
                report[mode] = dict(seconds=time.time() - start, tokens=tokens, texts=total)
                print(f"PASS {mode}: {sum(m['runs'] for m in total.values())} runs, {tokens} tokens equal, mean over texts "
                      f"{len(total) / sum(1 / m['tokens_per_second'] for m in total.values()):.1f} tokens/s, slowest step {max(m['slowest'] for m in total.values()) / CLOCK_HZ * 1000:.2f} ms", flush=True)
                args.output.write_text(json.dumps(report) + '\n')
    except CardError as error:
        raise SystemExit(f'FAIL: {error}')
    finally:
        windows.close()


if __name__ == '__main__':
    main()

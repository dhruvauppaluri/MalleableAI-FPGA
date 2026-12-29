"""One person's requests in order on the card, the word list following what they typed and what the card just answered.

  python -m tools.f2.day_run OUT.json PERSON DAY.json RUNS_DIR ROWS.npz --checkpoint DIR --card PCI [--repeat 3] [--rule RULE.json]

RUNS_DIR holds NAME-today.run and NAME-new.run (live_run prepare) for every request of the person, all with the deployed list. Arm
'today' keeps that list. Arm 'new' gets its list here, between two requests, by the rule of compiler/guesser_list.py: the prompt and the person's last
RECENT words, where the answers are the card's own. Nothing tells it the subject. The list's bytes are written to the card and
read back, timed; arm 'rule' is the same with the steps chosen by a table (compiler/copied_guess.py: StepRule); then the program is loaded whole, as every program is today. Every token must equal the reference, or, for a program
of `live_run open`, those of the first run: the output holds the texts, to be checked against the reference later.
"""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import pickle
import time

from compiler.copied_guess import CopiedGuess, StepRule
from compiler.f2_card import CLOCK_HZ, Card, PciWindows
from compiler.guesser_list import ListRows, apply, follow, patch

RECENT = 3000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('person', type=int)
    parser.add_argument('day', type=Path)
    parser.add_argument('runs', type=Path)
    parser.add_argument('rows', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--card', required=True)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--rule', type=Path)
    args = parser.parse_args()
    arms = ('today', 'new', 'rule') if args.rule else ('today', 'new')
    requests = [r for r in json.loads(args.day.read_text()) if r['person'] == args.person]
    rows = ListRows.load(args.rows, args.checkpoint).prepare()
    held = {}
    for request in requests:
        for arm in ('today', 'new'):
            with open(args.runs / f"{request['name']}-{arm}.run", 'rb') as file:     # our own file
                work = pickle.load(file)
            image = bytearray(work['program'].memory)
            held[request['name'], arm] = dict(work, image=image, program=replace(work['program'], memory=memoryview(image).cast('I')))
    done = []
    windows = PciWindows(args.card)
    try:
        with Card(windows) as card:
            gc.collect()
            gc.freeze()
            gc.disable()
            for repeat in range(args.repeat):
                for arm in arms[::-1] if repeat % 2 else arms:
                    recent, before = [], None
                    for request in requests:
                        work = held[request['name'], 'today' if arm == 'today' else 'new']
                        program, row = work['program'], dict(request, arm=arm, repeat=repeat)
                        if arm != 'today':
                            deployed = work.setdefault('deployed', program.live.words)
                            clock = [time.perf_counter()]
                            words = follow(list(deployed), work['prompt'] + recent)
                            clock.append(time.perf_counter())
                            program, writes = patch(program, words, rows)
                            clock.append(time.perf_counter())
                            if before is not None:     # what a card that keeps its program would have to write: places changed since the last request
                                _, needed = patch(replace(program, live=replace(program.live, words=before)), words, rows)
                                card.reset()
                                start = time.perf_counter()
                                for address, data in needed:
                                    card._store(address, data)
                                row.update(write_ms=1000 * (time.perf_counter() - start), bytes=sum(len(d) for _, d in needed),
                                           places=sum(a != b for a, b in zip(before, words)))
                            row.update(choose_ms=1000 * (clock[1] - clock[0]), patch_ms=1000 * (clock[2] - clock[1]))
                            apply(work['image'], writes)
                            work['program'], before = program, tuple(words)
                        text, kinds, cycles = card.generate(program, len(work['text']) - 1, copied=CopiedGuess(work['prompt']),
                                                           rule=StepRule.load(args.rule, program.live.lead) if arm == 'rule' else None)
                        if not work.get('known', True):
                            for one in ('today', 'new'):       # both guessers must give the same text
                                held[request['name'], one].update(text=text[:len(work['text'])], known=True)
                            row['open'] = text[:len(work['text'])]
                        if text[:len(work['text'])] != work['text']:
                            raise SystemExit(f"FAIL: {request['name']} {arm}: the text differs from the reference")
                        first, steps = sum(cycles[:program.prefill_syncs]), cycles[program.prefill_syncs:]
                        done.append(dict(row, made=len(text) - 1, steps=len(steps), cycles=sum(steps), slowest=max(steps), first_ms=1000 * first / CLOCK_HZ))
                        recent = list(dict.fromkeys(text[::-1] + work['prompt'][::-1] + recent))[:RECENT]
    finally:
        windows.close()
    args.output.write_text(json.dumps(done) + '\n')
    for arm in arms:
        mine = [r for r in done if r['arm'] == arm]
        print(f"{'ALL RUNS AGREE' if any('open' in r for r in done) else 'PASS'} person {args.person} {arm}: {len(mine)} runs, {sum(r['made'] for r in mine) * CLOCK_HZ / sum(r['cycles'] for r in mine):.1f} tokens/s")


if __name__ == '__main__':
    main()

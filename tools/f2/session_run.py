"""Play compiled live programs (ADR-0023) one after another as one session, with copies of the requests or a kept memory.

  python -m tools.f2.session_run OUT.json PROGRAM.run... (--card PCI | --simulator BINARY) [--repeat 3]

Each repeat runs every program in two arms, alternating which goes first: 'today' copies from each request alone, 'kept' also
from a CopyMemory that lives through all programs of that pass. Every generated text must equal the reference, else it fails.
Tokens per second are given only on the card; in simulation the steps are the measure.
"""
import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import pickle
import statistics

from compiler.copied_guess import CopiedGuess, CopyMemory, KeptCopies


def load(path):
    with path.open('rb') as file:                  # our own file: never load one from elsewhere
        work = pickle.load(file)
    work['program'] = replace(work['program'], memory=memoryview(work['program'].memory).cast('I'))
    return work


def add(totals, run):
    for key in ('tokens', 'steps', 'cycles'):
        totals[key] = totals.get(key, 0) + run[key]
    totals['slowest'] = max(totals.get('slowest', 0), run['slowest'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('programs', type=Path, nargs='+')
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--card', help='PCI address of the FPGA slot')
    where.add_argument('--simulator', help='RTL simulation binary')
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    from compiler.f2_card import CLOCK_HZ, Card, PciWindows
    if args.card:
        windows = PciWindows(args.card)
    else:
        from sim.f2_cosim import SimulatedWindows
        windows = SimulatedWindows(args.simulator, '+stall=0')
    runs, sources = [], []
    try:
        with Card(windows, timeout=60 if args.simulator else 10) as card:
            gc.collect()                           # a collection during a run would stop the host loop
            gc.freeze()
            gc.disable()
            for repeat in range(args.repeat):
                for arm in (('today', 'kept') if repeat % 2 == 0 else ('kept', 'today')):
                    memory = CopyMemory()
                    for path in args.programs:
                        work = load(path)          # one program in memory at a time
                        if card.version < work.get('version', 4):
                            raise SystemExit(f'{path}: the image has interface {card.version}, this program needs {work.get("version", 4)}')
                        program, tokens = work['program'], len(work['text']) - 1
                        copied = CopiedGuess(work['prompt']) if arm == 'today' else KeptCopies(work['prompt'], memory)
                        gc.collect()
                        text, kinds, cycles = card.generate(program, tokens, copied=copied)
                        if text[:tokens + 1] != work['text']:
                            raise SystemExit(f'FAIL: {arm}, {work["source"]}, repeat {repeat}: the text differs from the reference')
                        steps = cycles[program.prefill_syncs:]
                        if work['source'] not in sources:
                            sources.append(work['source'])
                        runs.append(dict(repeat=repeat, arm=arm, source=work['source'], tokens=tokens, steps=len(kinds),
                                         cycles=sum(steps), slowest=max(steps)))
                        print(f"{repeat} {arm} {work['source']}: {tokens} tokens in {len(kinds)} steps, {sum(steps)} cycles", flush=True)
    finally:
        windows.close()
    summary = {}
    for arm in ('today', 'kept'):
        for name in sources + ['session']:
            totals = {}
            for run in runs:
                if run['arm'] == arm and name in (run['source'], 'session'):
                    add(totals, run)
            rate = totals['tokens'] / totals['steps']
            totals.update(tokens_a_step=rate)
            if args.card:
                totals.update(tokens_per_second=totals['tokens'] / totals['cycles'] * CLOCK_HZ)
            summary.setdefault(arm, {})[name] = totals
    report = dict(where='F2 card' if args.card else 'RTL simulation', sources=sources, repeats=args.repeat, runs=runs, summary=summary)
    if args.card:
        report.update(clock_hz=CLOCK_HZ)
    args.output.write_text(json.dumps(report) + '\n')
    for name in sources + ['session']:
        line = f'{name}:'
        for arm in ('today', 'kept'):
            s = summary[arm][name]
            line += f" {arm} {s['tokens_a_step']:.3f} tokens a step"
            line += f", {s['tokens_per_second']:.1f} tokens/s;" if args.card else ';'
        print(line)
    print(f"PASS on {report['where']}: {len(sources)} programs, {args.repeat} repeats, every text equal to its reference, both arms")


if __name__ == '__main__':
    main()

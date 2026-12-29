"""Generate real text with guesses the card makes itself (ADR-0023), checked against the exact reference.

  prepare REF.npz GUESSER.npz OUT.run --checkpoint DIR --shifts S.npy     compile the live program
  open    TEXTS.json NAME TOKENS OPEN.npz                                 in place of REF, a prompt alone
  run     OUT.run RESULT.json --card PCI [--repeat 3] [--no-copies] [--rule RULE.json]       on the F2 card
          OUT.run RESULT.json --simulator BINARY                          in RTL simulation

REF comes from tools/f2/text_run.py. The run fails unless every generated token equals the reference.
With `open` a program is made without a reference: its runs must agree with each other, and the report holds the text, marked as not yet checked.
The time counted is from the last prompt token's result to the last generated token's, on the card's
clock, so the host's own work between steps is included.
"""
import argparse
from array import array
from dataclasses import replace
import gc
import json
from pathlib import Path
import pickle
import statistics

import numpy as np


def prepare(args):
    from compiler.fabric import FabricConfig
    from compiler.scaled_decoder import compile_scaled_decoder
    from optimizer.serving.guesser_export import load
    from tools.f2.text_run import workload
    data = np.load(args.reference)
    if not data['plain'] or not data['bytes']:
        raise SystemExit('live guessing needs a reference with one weight image and the byte cache')
    args.plain_weights = True
    prompt, picked = data['prompt'].tolist(), data['picked'].tolist()
    steps = len(picked) - len(prompt)
    room = 3 if args.three else 1                  # positions the last step may go past the text
    if args.three and not (args.spans and args.head_basis):
        raise SystemExit('three lanes go with --spans and --head-basis')
    spec, weights = workload(args, len(picked) + room)
    guesser = load(args.guesser, round(spec.get('rms_norm_eps', 1e-6) * (1 << 32)))
    if args.words:                                 # another word list of the same length (compiler/guesser_list.py)
        from compiler.guesser_list import ListRows, relist
        guesser = relist(guesser, json.loads(args.words.read_text()), ListRows.load(args.rows, args.checkpoint))
    known = 'hidden' in data
    if args.head_basis and not known:
        spec['head_basis'] = np.load(args.head_basis)
    elif args.head_basis:
        # The reference reads the whole head: go on only if the short list gives the same text.
        from optimizer.serving.head_study import check
        spec['head_basis'] = np.load(args.head_basis)
        picks, _, listed = check(np.asarray(weights['lm_head.weight'] if 'lm_head.weight' in weights else weights['model.embed_tokens.weight']),
                                 spec['head_basis'], data['hidden'])
        changed = [i for i in range(len(prompt) - 1, len(picked)) if picks[i] != picked[i]]
        if changed:
            raise SystemExit(f'the two-stage head changes the tokens at {changed}: this text needs a reference of its own')
        print('two-stage head: the same text, rows listed', round(float(listed.mean())))
    built = compile_scaled_decoder(spec, weights, prompt, steps + room, FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv'),
                                   stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=6 if args.three else 4, sides=3 if args.three else 2, batched=True,
                                   telemetry=True, guesser=guesser, joined=args.spans, spans=args.spans)
    built = replace(built, memory=bytes(memoryview(array('I', built.memory)).cast('B')))
    with open(args.output, 'wb') as file:
        pickle.dump(dict(program=built, version=7 if args.three else 6 if args.spans else 5 if args.head_basis else 4, prompt=prompt, text=picked[len(prompt) - 1:], known=known, source=args.reference.stem), file, protocol=5)
    print(args.output, 'prompt', len(prompt), 'tokens', steps, 'commands a step', len(next(iter(built.live.steps.values()))))


def open_text(args):
    prompt = json.loads(args.texts.read_text())[args.name]['prompt']
    np.savez(args.output, prompt=prompt, picked=np.zeros(len(prompt) + args.tokens, dtype=np.int64), plain=True, bytes=True)


def run(args):
    from compiler.copied_guess import CopiedGuess, StepRule
    from compiler.f2_card import CLOCK_HZ, Card, PciWindows
    with args.program.open('rb') as file:          # our own file: never load one from elsewhere
        work = pickle.load(file)
    program = replace(work['program'], memory=memoryview(work['program'].memory).cast('I'))
    tokens = len(work['text']) - 1
    if args.card:
        windows = PciWindows(args.card)
    else:
        from sim.f2_cosim import SimulatedWindows
        windows = SimulatedWindows(args.simulator, '+stall=0')
    runs = []
    try:
        with Card(windows, timeout=60 if args.simulator else 10) as card:
            if card.version < work.get('version', 4):
                raise SystemExit(f'the image has interface {card.version}, this program needs {work.get("version", 4)}')
            gc.collect()                           # a collection during a run would stop the host loop
            gc.freeze()
            gc.disable()
            for _ in range(args.repeat):
                text, kinds, cycles = card.generate(program, tokens, copied=None if args.no_copies else CopiedGuess(work['prompt']),
                                                     rule=StepRule.load(args.rule, program.live.lead) if args.rule else None)
                if not work.get('known', True) and not runs:
                    work['text'] = text[:tokens + 1]
                if text[:tokens + 1] != work['text']:
                    raise SystemExit('FAIL: the text differs from ' + ('the reference' if work.get('known', True) else 'the first run'))
                steps = cycles[program.prefill_syncs:]
                runs.append(dict(tokens=len(text) - 1, cycles=sum(steps), prompt_cycles=sum(cycles[:program.prefill_syncs]),
                                 step_cycles=list(steps), kinds=kinds))
    finally:
        windows.close()
    rate = statistics.median(r['tokens'] / r['cycles'] for r in runs)
    kinds, three = runs[0]['kinds'], len(runs[0]['kinds'][0]) > 3
    right = sum(kept - 1 for _, kept, *_ in kinds) if three else sum(right for _, right, _ in kinds)
    copied = sum('copy' in kind[3:] for kind in kinds) if three else sum(c for *_, c in kinds)
    report = dict(where='F2 card' if args.card else 'RTL simulation', source=work['source'], prompt_tokens=len(work['prompt']), copies=not args.no_copies, rule=bool(args.rule), checked=work.get('known', True), text=work['text'],
                  tokens_a_step=runs[0]['tokens'] / len(runs[0]['kinds']), runs=runs)
    if args.card:
        report.update(clock_hz=CLOCK_HZ, tokens_per_second=rate * CLOCK_HZ)
    args.output.write_text(json.dumps(report) + '\n')
    print(f"{'PASS' if report['checked'] else 'NOT YET CHECKED'} on {report['where']}: {work['source']}, {tokens} tokens equal over {len(runs)} runs, {len(runs[0]['kinds'])} steps, {right} guesses right, "
          f"{copied} copied; step {statistics.median(runs[0]['step_cycles']):.0f} cycles"
          + (f", {rate * CLOCK_HZ:.1f} tokens/s" if args.card else ' (simulated)'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    first, second, third = (commands.add_parser(name) for name in ('prepare', 'run', 'open'))
    third.add_argument('texts', type=Path)
    third.add_argument('name')
    third.add_argument('tokens', type=int)
    third.add_argument('output', type=Path)
    first.add_argument('reference', type=Path)
    first.add_argument('guesser', type=Path)
    first.add_argument('output', type=Path)
    first.add_argument('--checkpoint', type=Path, required=True)
    first.add_argument('--shifts', type=Path, required=True)
    first.add_argument('--head-basis', type=Path, help='two-stage head (ADR-0024), needs interface 5')
    first.add_argument('--spans', action='store_true', help='joined passes and one attend for all heads (ADR-0025), needs interface 6')
    first.add_argument('--three', action='store_true', help='three lanes and a second guesser (ADR-0027), needs interface 7')
    first.add_argument('--words', type=Path, help='JSON list of token ids in place of the guesser\'s own')
    first.add_argument('--rows', type=Path, help='with --words: the ROWS.npz of the guesser (guesser_export rows)')
    second.add_argument('program', type=Path)
    second.add_argument('output', type=Path)
    where = second.add_mutually_exclusive_group(required=True)
    where.add_argument('--card', help='PCI address of the FPGA slot')
    where.add_argument('--simulator')
    second.add_argument('--repeat', type=int, default=3)
    second.add_argument('--no-copies', action='store_true')
    second.add_argument('--rule', type=Path, help='table of steps (compiler/copied_guess.py: StepRule)')
    args = parser.parse_args()
    {'prepare': prepare, 'run': run, 'open': open_text}[args.command](args)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Run a decoder on the F2 card, check it bit for bit, and report latency.

  sudo .venv/bin/python -m tools.f2.run_card --card 0000:34:00.0 --shape qwen OUTPUT.json
  .venv/bin/python -m tools.f2.run_card --simulator build/f2_core8/Vf2_core_tb --shape tiny OUTPUT.json

Times come from the card's own cycle counter at its 250 MHz clock. A simulated
run reports cycles only. Every captured word must equal the integer reference,
on every repeat, or the tool fails. Load the image first; this never loads one.
"""
import argparse
from array import array
from dataclasses import replace
import gc
import json
from pathlib import Path
import pickle
import statistics
import subprocess
import time

from compiler.f2_card import CLOCK_HZ, Card, PciWindows
from compiler.fabric import FabricConfig
from compiler.scaled_decoder import compile_scaled_decoder
from sim.scaled_decoder_fixture import apply_rings, reference_with_state
from tests.test_fabric_decode import _spec, synthetic_weights

STREAM_BYTES = 1024                                # the current image; 128 for images before ADR-0018


def workload(args):
    """Spec, weights, prompt and a description of where the weights came from."""
    positions = args.prompt_tokens + args.decode_steps
    if args.checkpoint:
        from sim.qwen_checkpoint import load_qwen
        spec, weights = load_qwen(args.checkpoint, args.layers, positions)
        spec.update(compact_tied=True, residual_projection=True, weight_correction=not args.plain_weights)
        if args.shifts:
            import numpy as np
            spec['kv_shifts'] = np.load(args.shifts)
        prompt = [151643, 9707, 11, 1879]
        prompt = (prompt * (args.prompt_tokens//4 + 1))[:args.prompt_tokens]
        return spec, weights, prompt, f'Qwen3 checkpoint, {args.layers} layers'
    if args.shape == 'tiny':
        spec = _spec(n_layers=2, d_model=16, d_ff=32, n_heads=4, n_kv_heads=2, head_dim=8, vocab=32, seq=positions)
    elif args.shape == 'stories':
        spec = _spec(n_layers=5, d_model=64, n_heads=8, n_kv_heads=4, head_dim=8, d_ff=172, vocab=512, seq=positions)
    else:
        spec = _spec(d_model=1024, head_dim=128, n_heads=16, n_kv_heads=8, d_ff=3072, vocab=32, seq=positions)
        spec.update(pair_queries=True, residual_projection=True, qk_norm=True, rope_layout='half_split')
    prompt = [(1 + 6*i) % spec['vocab'] for i in range(args.prompt_tokens)]
    spec['weight_correction'] = not args.plain_weights
    weights = synthetic_weights(spec)
    if args.byte_cache:
        from sim.scaled_decoder_fixture import byte_cache
        byte_cache(spec, weights, prompt, args.decode_steps)
    return spec, weights, prompt, f'synthetic weights, {args.shape} shape'


def prepare(args):
    """Compile the program and compute the reference; slow for a real checkpoint."""
    spec, weights, prompt, source = workload(args)
    config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
    program = compile_scaled_decoder(spec, weights, prompt, args.decode_steps, config, telemetry=True,
                                     stream_bytes=args.stream_bytes, seq_engine=True, capture_intermediates=False, capture_logits=not args.tokens_only,
                                     pass_inputs=args.pass_inputs, sides=args.sides, batched=args.batched)
    expected = apply_rings(reference_with_state(spec, weights, prompt, args.decode_steps), program.observations, spec)
    expected = {name: tuple(int(word) & 0xffffffff for word in expected[name]) for name in program.observations}
    program = replace(program, memory=bytes(memoryview(array('I', program.memory)).cast('B')))
    return dict(program=program, expected=expected, stream_bytes=args.stream_bytes, prompt=prompt, source=source, decode_steps=args.decode_steps, version=interface(args))


def interface(args):
    """The first image version that has every command of the program."""
    return 4 if args.sides > 1 or args.batched else 3 if args.shifts or getattr(args, 'byte_cache', False) else 1


def run_once(card, program, timeout):
    card.load(program)
    card.execute()
    deadline = time.monotonic() + timeout
    # No sleep: the same loop refills the command ring.
    while not card.poll():
        if time.monotonic() > deadline:
            raise TimeoutError(f'run did not finish in {timeout} s')
    return card.collect()


def summarize(cycles, prefill_syncs):
    decode = cycles[prefill_syncs:]
    return {'first_token_cycles': sum(cycles[:prefill_syncs]), 'decode_cycles': list(decode),
            'decode_cycles_median': statistics.median(decode) if decode else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--card', metavar='PCI_ADDRESS')
    where.add_argument('--simulator', type=Path)
    where.add_argument('--prepare', action='store_true', help='write the compiled run to OUTPUT, for --run')
    parser.add_argument('output', type=Path)
    parser.add_argument('--shape', choices=('tiny', 'stories', 'qwen'), default='tiny')
    parser.add_argument('--checkpoint', type=Path, help='local Qwen3 directory; replaces --shape')
    parser.add_argument('--run', type=Path, help='a file this tool wrote with --prepare; replaces the workload options')
    parser.add_argument('--stream-bytes', type=int, choices=(128, 1024), default=STREAM_BYTES)
    parser.add_argument('--tokens-only', action='store_true',
                        help='check tokens and KV state but do not store the logits, which takes card time')
    parser.add_argument('--plain-weights', action='store_true', help='no weight correction pass (ADR-0020)')
    parser.add_argument('--byte-cache', action='store_true', help='the same for synthetic weights')
    parser.add_argument('--pass-inputs', type=int, choices=(2, 4), help='vectors a weight pass of the image serves')
    parser.add_argument('--sides', type=int, choices=(1, 2), default=1, help='position lanes to use (ADR-0021)')
    parser.add_argument('--batched', action='store_true', help='batched vector commands (ADR-0022)')
    parser.add_argument('--shifts', type=Path, help='byte key and value cache with these shifts (ADR-0019)')
    parser.add_argument('--layers', type=int, default=28)
    parser.add_argument('--prompt-tokens', type=int, default=4)
    parser.add_argument('--decode-steps', type=int, default=4)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=120, help='seconds for each run')
    args = parser.parse_args()
    if min(args.prompt_tokens, args.decode_steps, args.repeat) < 1:
        parser.error('counts must be at least one')
    if args.card and not (args.run or args.checkpoint) and args.shape != 'qwen':
        parser.error('the F2 image has a head size of 128: use --shape qwen, --checkpoint or --run')

    if args.prepare:
        with args.output.open('wb') as target:
            pickle.dump(prepare(args), target, protocol=5)
        return
    if args.run:
        with args.run.open('rb') as source:       # our own file: never load one from elsewhere
            work = pickle.load(source)
    else:
        work = prepare(args)
    program, expected = work['program'], work['expected']
    program = replace(program, memory=memoryview(program.memory).cast('I'))
    if args.card:
        windows = PciWindows(args.card)
    else:
        from sim.f2_cosim import SimulatedWindows
        windows = SimulatedWindows(args.simulator, '+stall=1')
    try:
        with Card(windows, timeout=60 if args.simulator else 10) as card:
            wanted = work.get('stream_bytes', 128)       # runs prepared before ADR-0018
            if card.stream_bytes != wanted:
                raise SystemExit(f'the card streams {card.stream_bytes} bytes a beat, the run needs {wanted}')
            if card.version < work.get('version', 1):
                raise SystemExit(f"the image has interface {card.version}, the run needs {work['version']}")
            runs, words = [], 0
            gc.collect()                       # a collection of these large objects during a run
            gc.freeze()                        # stops the refill of the ring for about 150 ms
            gc.disable()
            for _ in range(args.repeat):
                result = run_once(card, program, args.timeout)
                for name, got in result.observations.items():
                    if got != expected[name]:
                        raise SystemExit(f'FAIL: {name} differs from the reference')
                    words += len(got)
                runs.append(summarize(result.cycles, program.prefill_syncs)
                            | {'load_seconds': card.load_seconds, 'counters': list(result.counters)})
    finally:
        windows.close()

    report = {'where': 'F2 card' if args.card else 'RTL simulation', 'workload': work['source'], 'prompt': work['prompt'],
              'decode_steps': work['decode_steps'], 'commands': len(program.commands),
              'memory_bytes': 4*len(program.memory), 'checked_words': words, 'runs': runs,
              'commit': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}
    first = statistics.median(run['first_token_cycles'] for run in runs)
    step = statistics.median(c for run in runs for c in run['decode_cycles'])
    line = f"PASS on {report['where']}: {words} words match over {args.repeat} runs; "
    if args.card:
        report['clock_hz'] = CLOCK_HZ
        report['time_to_first_token_ms'] = 1e3*first/CLOCK_HZ
        report['inter_token_ms'] = 1e3*step/CLOCK_HZ
        report['decode_tokens_per_second'] = CLOCK_HZ/step
        line += (f"first token {report['time_to_first_token_ms']:.3f} ms, inter-token "
                 f"{report['inter_token_ms']:.3f} ms, {report['decode_tokens_per_second']:.1f} tokens/s")
    else:
        line += f'first token {first:.0f} cycles, decode step {step:.0f} cycles (simulated)'
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(line)


if __name__ == '__main__':
    main()

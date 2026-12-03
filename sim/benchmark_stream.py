"""Compare DMA-staged GEMV with wide-port STREAM_GEMV on one decoder shape.

Both modes compile the same scaled Q16 decoder and must pass the same
bit-exact token/logit checks. Per-token hardware counters are read back from
external memory (COUNTER_SNAPSHOT + DMA_STORE). Results are simulator cycles
with no assumed clock.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess

from compiler.codegen import COUNTER_NAMES
from compiler.fabric import FabricConfig
from compiler.scaled_decoder import compile_scaled_decoder
from sim.scaled_decoder_fixture import reference
from sim.v2_decoder_fixture import write_fixture
from tests.test_fabric_decode import _spec, synthetic_weights

TOKEN = re.compile(r'TOKEN step=(\d+) cycles=(\d+) read_bytes=(\d+) write_bytes=(\d+)')


def stories_shape(prompt, decode_steps):
    """Stories260K dimensions with synthetic weights (no checkpoint needed)."""
    return _spec(n_layers=5, d_model=64, n_heads=8, n_kv_heads=4, head_dim=8, d_ff=172,
                 vocab=512, seq=len(prompt) + decode_steps)


def read_counters(result_path, addresses):
    words = [int(line, 16) for line in Path(result_path).read_text().split() if not line.startswith('//')]
    rows = []
    for address in addresses:
        pairs = words[address:address + 2 * len(COUNTER_NAMES)]
        rows.append({name: pairs[2 * i] | (pairs[2 * i + 1] << 32)
                     for i, name in enumerate(COUNTER_NAMES)})
    return rows


def run_mode(simulator, build, spec, weights, prompt, decode_steps, stream_bytes, stall_mode,
             fuse_scales=True, prefill_batch=4, legacy_simulator=None):
    name = ('staged' if not stream_bytes else 'stream' if not fuse_scales
            else 'stream-fused' if prefill_batch == 1 else f'fused-batch{prefill_batch}')
    prefix = Path(build) / f'bench_{name}'
    config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
    program = compile_scaled_decoder(spec, weights, prompt, decode_steps, config,
                                     capture_intermediates=False, stream_bytes=stream_bytes,
                                     telemetry=True, fuse_scales=fuse_scales,
                                     prefill_batch=prefill_batch)
    expected = reference(spec, weights, prompt, decode_steps)
    write_fixture(prefix, program, expected)
    result = prefix.with_suffix('.result.hex')
    if stream_bytes is None or not fuse_scales:
        # Staged GEMV and the unfused stream use legacy opcodes (column GEMV, requantise).
        if legacy_simulator is None:
            raise ValueError('the staged and unfused baselines need --legacy (a LEGACY_OPS=1 simulator)')
        simulator = legacy_simulator
    run = subprocess.run([simulator, f'+decoder={prefix}', f'+stall_mode={stall_mode}',
                          f'+result={result}'], capture_output=True, text=True, check=False)
    if run.returncode != 0 or 'PASS: RTL decoder verified' not in run.stdout:
        raise RuntimeError(f'{name} simulation failed:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}')
    tokens = [dict(step=int(m[1]), cycles=int(m[2]), narrow_read_bytes=int(m[3]),
                   narrow_write_bytes=int(m[4])) for m in TOKEN.finditer(run.stdout)]
    counters = read_counters(result, program.telemetry)
    previous = None
    for token, snapshot in zip(tokens, counters):
        token['counters'] = ({k: v - previous[k] for k, v in snapshot.items()}
                             if previous else snapshot)
        previous = snapshot
    return {
        'mode': name, 'stream_bytes': stream_bytes, 'fuse_scales': bool(stream_bytes and fuse_scales),
        'stall_mode': stall_mode,
        'commands': len(program.commands), 'scratch_words': program.scratch_words,
        'external_words': len(program.memory), 'tokens': tokens,
        'prefill_batch': prefill_batch if stream_bytes and fuse_scales else 1,
        'total_cycles': sum(t['cycles'] for t in tokens),
        # Each SYNC ends a prefill batch or one decode step.
        'time_to_first_token_cycles': sum(t['cycles'] for t in tokens[:program.prefill_syncs]),
        'decode_cycles_per_token': (sum(t['cycles'] for t in tokens[program.prefill_syncs:])
                                    / max(1, len(tokens) - program.prefill_syncs)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('simulator', help='Verilator Vv2_axi_top_tb binary')
    parser.add_argument('output', type=Path)
    parser.add_argument('--build', type=Path, default=Path('build'))
    parser.add_argument('--prompt', default='1,7,11')
    parser.add_argument('--decode-steps', type=int, default=4)
    parser.add_argument('--legacy', default=None,
                        help='LEGACY_OPS=1 simulator, used only for the staged-GEMV baseline row')
    parser.add_argument('--lanes', nargs='*', default=[], metavar='N=SIMULATOR',
                        help='extra simulators built with VECTOR_LANES=N (fused stream mode)')
    args = parser.parse_args()
    prompt = tuple(int(t) for t in args.prompt.split(','))
    spec = stories_shape(prompt, args.decode_steps)
    weights = synthetic_weights(spec)
    modes = ((None, True, 1), (32, False, 1), (32, True, 1), (32, True, 4))
    runs = [run_mode(args.simulator, args.build, spec, weights, prompt, args.decode_steps, sb, stall,
                     fuse, batch, args.legacy)
            for stall in (0, 3) for sb, fuse, batch in modes]
    lane_runs = []
    for item in args.lanes:
        lanes, simulator = item.split('=', 1)
        for stall in (0, 3):
            run = run_mode(simulator, args.build, spec, weights, prompt, args.decode_steps, 32, stall,
                           True, 4)
            run['vector_lanes'] = int(lanes)
            lane_runs.append(run)
    source = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in (
        'rtl/controller/v2_axi_top.sv', 'rtl/compute/stream_gemv.sv',
        'rtl/memory/axi_stream_reader.sv', 'compiler/scaled_decoder.py', 'compiler/codegen.py',
        'sim/v2_axi_top_tb.sv', 'sim/benchmark_stream.py')}
    result = {
        'provenance': 'Verilator simulation cycles; synthetic Stories260K-shaped weights; no clock assumed',
        'spec': spec, 'prompt': list(prompt), 'decode_steps': args.decode_steps,
        'wide_port_latency_cycles': 12, 'stream_outstanding_bursts': 4,
        'python': platform.python_version(), 'source_sha256': source, 'runs': runs,
        'default_vector_lanes': 4, 'lane_sweep': lane_runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for run in runs + lane_runs:
        print(f"{run['mode']:12s} lanes={run.get('vector_lanes', 4)} stall={run['stall_mode']} scratch={run['scratch_words']:6d} "
              f"ttft={run['time_to_first_token_cycles']:8d} decode/token={run['decode_cycles_per_token']:9.1f}")


if __name__ == '__main__':
    main()

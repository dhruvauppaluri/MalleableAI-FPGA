"""Measure cycle and AXI costs of fixed column counts on the scaled checkpoint."""

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import shlex
import subprocess

import numpy as np

from compiler.fabric import FabricConfig
from sim.scaled_decoder_fixture import make_fixture
from sim.validate_v2_checkpoint import load_checkpoint


PROMPT = (1, 7, 11)
DECODE_STEPS = 4
LANES = 16
MEMORY_SEED = 0x581FCD29
COLUMNS = (1, 2, 4, 8)
STALL_MODES = (0, 3)
TOKEN_RECORD = re.compile(
    r'^TOKEN step=(\d+) cycles=(\d+) read_bytes=(\d+) write_bytes=(\d+) '
    r'overlap=(\d+) axi_stalls=(\d+) conflict=(\d+)$', re.MULTILINE)
COMPLETION = re.compile(r'^PASS: RTL decoder verified (\d+) tokens and (\d+) reference words$', re.MULTILINE)
METRICS = ('cycles', 'read_bytes', 'write_bytes', 'overlap', 'axi_stalls', 'conflict')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def provenance(executable, checkpoint, verilator):
    manifest = executable.with_name(executable.name + '__verFiles.dat')
    lines = manifest.read_text(encoding='utf-8').splitlines()
    flags = next(shlex.split(line)[1] for line in lines if line.startswith('C '))
    simulation_sources = sorted(Path(record[-1]) for line in lines if line.startswith('S ')
                                for record in [shlex.split(line)]
                                if record[-1].startswith(('rtl/', 'sim/')))
    if not simulation_sources or any(source.stat().st_mtime_ns > executable.stat().st_mtime_ns
                                     for source in simulation_sources):
        raise RuntimeError('rebuild the checkpoint testbench from the current RTL and bench sources')
    compiler_sources = [
        Path(name) for name in (
            'compiler/codegen.py', 'compiler/decoder.py', 'compiler/fabric.py', 'compiler/isa.py',
            'compiler/scaled_decoder.py', 'compiler/scaled_integer.py',
            'sim/benchmark_scaled_decoder.py', 'sim/scaled_decoder_fixture.py',
            'sim/v2_decoder_fixture.py', 'sim/validate_v2_checkpoint.py',
        )
    ]
    return {
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'source_sha256': {str(path): digest(path) for path in sorted(
            [*compiler_sources, *simulation_sources])},
        'checkpoint_sha256': digest(checkpoint),
        'executable_sha256': digest(executable),
        'verilator': subprocess.check_output([verilator, '--version'], text=True).strip(),
        'verilator_build_flags': flags,
        'reproduce': 'python -m sim.benchmark_scaled_decoder CHECKPOINT --executable build/scaled_checkpoint/Vv2_axi_top_tb',
        'numpy': np.__version__,
    }


def run_case(executable, prefix, stall_mode, expected_checks):
    label = f'{prefix.name}-stall{stall_mode}'
    flags = [f'+decoder={prefix}', f'+decoder_seed={MEMORY_SEED:x}', f'+stall_mode={stall_mode}',
             '+replay_epochs']
    result = subprocess.run([str(executable), *flags], capture_output=True, text=True, timeout=120)
    prefix.with_name(label).with_suffix('.log').write_text(
        result.stdout + result.stderr, encoding='utf-8')
    result.check_returncode()
    tokens = [{name: int(value) for name, value in zip(('step', *METRICS), match.groups())}
              for match in TOKEN_RECORD.finditer(result.stdout)]
    completion = COMPLETION.search(result.stdout)
    steps = len(PROMPT) + DECODE_STEPS
    if ([token['step'] for token in tokens] != list(range(steps)) or completion is None
            or tuple(map(int, completion.groups())) != (steps, expected_checks)):
        raise RuntimeError(f'incomplete decoder simulation {label}')

    prefill, decode = tokens[:len(PROMPT)], tokens[len(PROMPT):]
    return {
        'stall_mode': stall_mode,
        'simulation_flags': flags[1:],
        'verified_words': expected_checks,
        'prefill': {metric: sum(token[metric] for token in prefill) for metric in METRICS},
        'decode': {metric: sum(token[metric] for token in decode) for metric in METRICS},
        'tokens': tokens,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--executable', type=Path, default=Path('build/scaled_checkpoint/Vv2_axi_top_tb'))
    parser.add_argument('--verilator', default='verilator')
    parser.add_argument('--workdir', type=Path, default=Path('build/scaled_performance'))
    parser.add_argument('--output', type=Path, default=Path('build/scaled_performance/results.json'))
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    source = provenance(args.executable, args.checkpoint, args.verilator)
    spec, weights = load_checkpoint(args.checkpoint)
    fixtures = {}
    first_program = None
    for columns in COLUMNS:
        prefix = args.workdir / f'columns{columns}'
        config = FabricConfig(active_columns=columns, active_lanes=LANES, exec_mode='gemv')
        program = make_fixture(prefix, spec, weights, PROMPT, DECODE_STEPS, config=config,
                               capture_intermediates=False)
        if first_program is None:
            first_program = program
        elif (program.commands[1:] != first_program.commands[1:]
              or program.memory != first_program.memory
              or program.observations != first_program.observations):
            raise RuntimeError(f'{columns} columns changed the program beyond initial configuration')
        fixtures[columns] = {
            'prefix': prefix,
            'commands': len(program.commands),
            'scratch_words': program.scratch_words,
            'checks': sum(size for _, size in program.observations.values()),
            'fixture_sha256': {suffix[1:]: digest(prefix.with_suffix(suffix))
                               for suffix in ('.commands', '.memory', '.sizes', '.checks')},
        }

    cases = []
    for stall_mode, columns in itertools.product(STALL_MODES, COLUMNS):
        fixture = fixtures[columns]
        case = run_case(args.executable.resolve(), fixture['prefix'], stall_mode, fixture['checks'])
        cases.append({'columns': columns, 'commands': fixture['commands'],
                      'scratch_words': fixture['scratch_words'],
                      'fixture_sha256': fixture['fixture_sha256'], **case})
        print(f'stall={stall_mode} columns={columns} prefill={case["prefill"]["cycles"]} cycles '
              f'decode={case["decode"]["cycles"]} cycles', flush=True)

    for phase, metric in itertools.product(('prefill', 'decode'), ('read_bytes', 'write_bytes')):
        if len({case[phase][metric] for case in cases}) != 1:
            raise RuntimeError('matched configurations transferred different AXI byte counts')
    if provenance(args.executable, args.checkpoint, args.verilator) != source:
        raise RuntimeError('source or executable changed during simulation')

    evidence = {
        'schema_version': 1,
        'metric_origin': 'RTL simulation cycles and AXI handshakes',
        'workload': {'prompt_ids': PROMPT, 'greedy_decode_positions': DECODE_STEPS,
                     'active_lanes': LANES, 'memory_seed_hex': f'{MEMORY_SEED:08x}'},
        'memory_model': {
            '0': 'AXI slave accepts transfers without injected stalls',
            '3': 'deterministic random and congested AXI backpressure with matched per-token epochs',
        },
        'measurement': (
            'Intermediate capture is disabled. Logits and greedy token stores remain enabled at each '
            'position. KV traffic is part of decoder execution. Reference verification runs after '
            'the final synchronization and does not contribute to reported cycles. First prefill '
            'position includes configuration and embedding, table and prompt loads. The schedule '
            'runs the vocabulary head for each prompt position.'
        ),
        'provenance': source,
        'cases': cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

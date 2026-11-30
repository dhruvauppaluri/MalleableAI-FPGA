"""Run matched decoder fixtures with candidate AXI and compute schedules."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import shlex
import subprocess

from sim.v2_decoder_fixture import make_fixture


def run_case(executable, directory, *, label, width, kv_heads, prompt_length, decode_steps,
             columns, lanes, weight_seed, memory_seed, stall_mode, weight_policy, vvp,
             column_schedule=None):
    prefix = directory / label
    program = make_fixture(
        prefix, width=width, kv_heads=kv_heads, prompt_length=prompt_length,
        decode_steps=decode_steps, columns=columns, lanes=lanes, weight_seed=weight_seed,
        weight_policy=weight_policy, measure=True, column_schedule=column_schedule,
    )
    command = [*shlex.split(vvp), str(executable), f'+decoder={prefix}',
               f'+decoder_seed={memory_seed:x}', f'+stall_mode={stall_mode}', '+replay_epochs']
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=True)
    prefix.with_suffix('.log').write_text(result.stdout, encoding='utf-8')
    tokens = []
    for line in result.stdout.splitlines():
        if line.startswith('TOKEN '):
            tokens.append({name: int(value) for name, value in
                           (field.split('=') for field in line.split()[1:])})
    if len(tokens) != prompt_length + decode_steps or 'PASS: RTL decoder verified' not in result.stdout:
        raise RuntimeError(f'incomplete decoder simulation {label}')
    return dict(label=label, width=width, kv_heads=kv_heads, prompt_length=prompt_length,
                decode_steps=decode_steps, columns=columns, lanes=lanes, weight_seed=weight_seed,
                memory_seed=memory_seed, stall_mode=stall_mode, weight_policy=weight_policy,
                scratch_words=program.scratch_words, command=command, tokens=tokens,
                column_schedule=column_schedule,
                ttft_cycles=sum(t['cycles'] for t in tokens[:prompt_length]),
                decode_cycles=sum(t['cycles'] for t in tokens[prompt_length:]),
                bit_exact=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, default=Path('build/v2_decoder_tb.out'))
    parser.add_argument('--output', type=Path, default=Path('build/v2_decoder_benchmarks'))
    parser.add_argument('--vvp', default='vvp')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--study', choices=('memory', 'scheduler'), default='memory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.study == 'memory':
        experiments = itertools.product(((8, 1, 2), (16, 2, 4), (16, 2, 12)),
                                        (0, 1, 2, 3), ('stream', 'prefetch', 'resident'))
        cases = [(width, kv, prompt, stall, policy, 8, 17, 0x581fcd29)
                 for (width, kv, prompt), stall, policy in experiments]
    else:
        experiments = itertools.product(((8, 1, 4), (12, 1, 4), (16, 2, 6)),
                                        (1, 2, 3), (2, 4, 8), (17, 23))
        cases = [(width, kv, prompt, stall, 'prefetch', columns, seed, 0x581fcd29 ^ seed)
                 for (width, kv, prompt), stall, columns, seed in experiments]

    def run(case):
        width, kv, prompt, stall, policy, columns, weight_seed, memory_seed = case
        label = f'w{width}-p{prompt}-s{stall}-{policy}-c{columns}-seed{weight_seed}'
        return run_case(args.executable, args.output, label=label, width=width, kv_heads=kv,
                        prompt_length=prompt, decode_steps=4, columns=columns, lanes=16,
                        weight_seed=weight_seed, memory_seed=memory_seed, stall_mode=stall,
                        weight_policy=policy, vvp=args.vvp)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, cases))
    version = subprocess.run([*shlex.split(args.vvp), '-V'], capture_output=True,
                             text=True, check=True)
    version_text = (version.stdout + version.stderr).splitlines()
    provenance = {
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'tool': next(line for line in version_text if line.strip()),
        'working_tree_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'])),
        'precision': 'packed INT8, signed INT32 accumulators',
        'clock_source': 'simulation cycles, no Fmax assumption',
        'memory_model': '32-bit single outstanding AXI, deterministic per-token replay epochs',
        'study': args.study,
        'cases': rows,
    }
    output = args.output / 'results.json'
    output.write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    print(f'Verified {len(rows)} matched decoder simulations in {output}')


if __name__ == '__main__':
    main()

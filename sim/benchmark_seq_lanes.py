"""Simulated-cycle study: KV through the sequence state engine, and HBM lanes.

Builds Verilator product testbenches for HBM_LANES in --lanes (AXI3 16-beat
bursts, 256-byte stripes, local addressing), runs one synthetic decoder
(head 8, two KV heads, a 40-token prompt and 8 decoded tokens) with the KV
cache staged through scratch and through the sequence state engine, under
nominal (stall mode 0) and congested (mode 3) memory, and records per-token
cycles and narrow-port traffic of the decode steps.

These are simulator cycles of the RTL against a behavioural memory model. They
are not F2 clock rates, bandwidths or tokens per second.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess

PROMPT = '3,10,17,24,31,6,13,20,27,2,9,16,23,30,5,12,19,26,1,8,15,22,29,4,11,18,25,0,7,14,21,28,3,10,17,24,31,6,13,20'
TOKEN = re.compile(r'TOKEN step=(\d+) cycles=(\d+) read_bytes=(\d+) write_bytes=(\d+)')


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def build(lanes, root):
    mdir = root / f'bench_hbm{lanes}'
    rtl = run(['make', '-s', '-p', '-n']).split('V2_AXI_RTL := ', 1)[1].split('\n', 1)[0].split()
    run(['verilator', '--binary', '--timing', '-Wno-fatal', '-j', '4', '--top-module', 'v2_axi_top_tb',
         '-GHEAD_DIM=8', '-GSCRATCH_WORDS=65536', '-GAXI_WORDS=262144', '-GPROGRAM_WORDS=8192',
         '-GCHECK_WORDS=131072', '-GWATCHDOG_NS=200000000', '-GLEGACY_OPS=0', f'-GHBM_LANES={lanes}',
         '-GLANE_STRIPE=256', '-GLANE_MAX_BURST=16', '-GLANE_LOCAL_ADDRESSING=1',
         '--Mdir', str(mdir), *rtl, 'sim/v2_axi_top_tb.sv'])
    return mdir / 'Vv2_axi_top_tb'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--lanes', default='1,2,4,8')
    parser.add_argument('--build', type=Path, default=Path('build'))
    parser.add_argument('--lane-rate', type=int, default=1,
                        help='each lane returns at most one beat every N cycles')
    parser.add_argument('--modes', default='staged,seq')
    args = parser.parse_args()
    fixtures = {}
    for mode in args.modes.split(','):
        prefix = args.build / f'bench_{mode}'
        run(['python3', 'sim/scaled_decoder_fixture.py', str(prefix), '--head-dim', '8', '--kv-heads', '2',
             '--stream-bytes', '32', '--telemetry', '--no-intermediates', '--decode-steps', '8',
             '--prompt', PROMPT, *(['--seq-engine'] if mode == 'seq' else [])], env={**os.environ, 'PYTHONPATH': '.'})
        fixtures[mode] = prefix
    rows = []
    for lanes in [int(x) for x in args.lanes.split(',')]:
        binary = build(lanes, args.build)
        for mode, prefix in fixtures.items():
            for stall in (0, 3):
                out = run([str(binary), f'+decoder={prefix}', f'+stall_mode={stall}',
                           f'+lane_rate={args.lane_rate}'])
                if 'PASS: RTL decoder verified' not in out:
                    raise SystemExit(f'not bit-exact: lanes={lanes} {mode} stall={stall}')
                steps = [tuple(map(int, m)) for m in TOKEN.findall(out)]
                decode = [s for s in steps if s[0] >= 10]          # 10 prefill batches, then 8 decode steps
                rows.append({
                    'hbm_lanes': lanes, 'kv_path': mode, 'stall_mode': stall,
                    'decode_cycles_per_token': round(sum(s[1] for s in decode) / len(decode), 1),
                    'last_decode_cycles': decode[-1][1],
                    'narrow_read_bytes_last_token': decode[-1][2],
                    'narrow_write_bytes_last_token': decode[-1][3],
                    'bit_exact': True,
                })
                print(rows[-1])
    commit = run(['git', 'rev-parse', 'HEAD']).strip()
    record = {
        'what': 'Simulated RTL cycles per decoded token; not F2 rates',
        'workload': {'model': 'synthetic, d=16, 2 layers, head_dim 8, 2 Q heads, 2 KV heads',
                     'prompt_tokens': 40, 'decode_tokens': 8, 'stream_bytes': 32},
        'memory_model': 'sim/v2_axi_top_tb.sv lanes: latency 12 + 3*lane cycles, LFSR stalls in modes 1-3',
        'lane_config': {'stripe_bytes': 256, 'max_burst': 16, 'local_addressing': True,
                        'lane_rate_cycles_per_beat': args.lane_rate},
        'source_commit': commit,
        'tools': {'verilator': run(['verilator', '--version']).strip(), 'python': platform.python_version()},
        'rows': rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1) + '\n')


if __name__ == '__main__':
    main()

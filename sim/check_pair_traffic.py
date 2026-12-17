"""Compare a paired and single-query sequence run using RTL counters."""
import argparse
from pathlib import Path
import re
import subprocess


def run(binary, prefix):
    output = subprocess.run([str(binary), '+decoder=' + str(prefix), '+stall_mode=3'],
                            text=True, stdout=subprocess.PIPE, check=True).stdout
    print(output, end='')
    counts = re.findall(r'^SEQ read_beats=(\d+) write_beats=(\d+) starved_cycles=(\d+)$', output, re.M)
    if len(counts) != 1 or not re.search(r'^PASS: RTL decoder verified [1-9]\d* tokens and [1-9]\d* reference words$', output, re.M):
        raise ValueError('missing RTL checks or sequence telemetry')
    return tuple(map(int, counts[0]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'single', 'pair'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for suffix in ('.checks', '.memory'):
        if args.single.with_suffix(suffix).read_bytes() != args.pair.with_suffix(suffix).read_bytes():
            raise ValueError('different fixture data: ' + suffix)
    single = run(args.binary, args.single)
    pair = run(args.binary, args.pair)
    if single[0] != pair[0] * 2 or not pair[0] or pair[1] != single[1] or not pair[1]:
        raise ValueError(f'unexpected sequence traffic {single=} {pair=}')

"""Audit two complete wide Qwen fixtures and their ordered simulator logs."""
import argparse
import hashlib
import re
from pathlib import Path

from sim.checked_rtl import FAILURE


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def audit(cold, warm, logs):
    for suffix in ('.memory', '.high', '.checks'):
        value = digest(cold.with_suffix(suffix))
        if value != digest(warm.with_suffix(suffix)):
            raise ValueError(f'fixture mismatch for {suffix}')
        print(suffix, value)
    commands = []
    for prefix in (cold, warm):
        words = [int(w, 16) for w in prefix.with_suffix('.commands').read_text().split()]
        sizes = [int(w, 16) for w in prefix.with_suffix('.sizes').read_text().split()]
        if sizes[0] != len(words) or sizes[2] != 5288030:
            raise ValueError('unexpected fixture dimensions')
        # Codegen stores the absolute command index modulo 256 in bits 8..15.
        if any((w >> 8) & 255 != i % 256 for i, w in enumerate(words)):
            raise ValueError('invalid command tag')
        commands.append([w & ~0xff00 for w in words])
    baseline, hinted = commands
    if len(hinted) != len(baseline) + 27 or [w for w in hinted if w & 255 != 24] != baseline:
        raise ValueError('expected exactly 27 inserted prefetch commands')
    output = '\n'.join(path.read_text() for path in logs)
    if FAILURE.search(output):
        raise ValueError('simulator failure')
    runs = output.split('PASS: RTL decoder verified 2 tokens and 5288030 reference words')
    if len(runs) != 3 or re.search(r'^(TOKEN |SEQ |HINT )', runs[-1], re.M):
        raise ValueError('expected exactly two completed runs')
    stats = []
    for idx, run in enumerate(runs[:2]):
        cycles = re.findall(r'^TOKEN step=(\d+) cycles=(\d+)', run, re.M)
        seq = re.findall(r'^SEQ read_beats=(\d+) write_beats=(\d+) starved_cycles=(\d+)', run, re.M)
        hints = re.findall(r'^HINT requests=(\d+) simultaneous_stream_cycles=(\d+)', run, re.M)
        if [t for t, _ in cycles] != ['0', '1'] or len(seq) != 1:
            raise ValueError('missing synchronization or sequence counters')
        if (not idx and hints) or (idx and (len(hints) != 1 or hints[0][0] != '27' or int(hints[0][1]) <= 0)):
            raise ValueError('unexpected hint coverage')
        stats.append(tuple(map(int, seq[0])))
        print('warm' if idx else 'cold', 'prefill', cycles[0][1], 'decode', cycles[1][1],
              'sequence reads, writes, wait', *stats[-1])
    if stats[0][:2] != stats[1][:2] or stats[0][2] <= stats[1][2]:
        raise ValueError('expected lower attention wait at equal traffic')
    print('PASS: matched Qwen fixtures and reduced sequence wait at equal traffic')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cold', type=Path)
    parser.add_argument('warm', type=Path)
    parser.add_argument('logs', type=Path, nargs='+')
    args = parser.parse_args()
    audit(args.cold, args.warm, args.logs)

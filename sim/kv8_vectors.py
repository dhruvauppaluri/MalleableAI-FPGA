"""Random commands for kv8_unit_tb.sv with results from compiler/kv8.py."""
import argparse
from pathlib import Path

import numpy as np

from compiler import kv8


def words(values):
    return np.asarray(values, dtype=np.int64).astype(np.uint32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--head-dim', type=int, default=128)
    parser.add_argument('--positions', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    rng, hd, limit = np.random.default_rng(args.seed), args.head_dim, args.positions
    commands, beats, checks = [], [], []
    # Scratch: queries, shift table, sources, packed output, attention output.
    query_at, table_at, source_at, packed_at, output_at = 3, 1031, 2048, 5121, 6150
    sizes = [1, 2, 3, limit, int(rng.integers(4, limit)), int(rng.integers(4, limit)), 1, 5]
    for case, count in enumerate(sizes):
        spread = [0.01, 1, 8, 1, 60, 1, 30000, 1][case]
        shifts = rng.integers(0, [25, 20, 14, 12, 14, 20, 24, 1][case] + 1 if case != 0 else 25, size=(2, hd))
        shifts = np.minimum(shifts, kv8.MAX_SHIFT)
        query = np.clip(rng.normal(size=(2, hd)) * spread * 65536, -2**31, 2**31 - 1).astype(np.int64)
        if case == 2:
            query[0] = 0
            query[1, 0] = -2**31
        if case == 6:
            shifts[:] = kv8.MAX_SHIFT
            query[:] = rng.choice([-2**31, 2**31 - 1], size=(2, hd))
        keys = rng.integers(-127, 128, size=(count, hd))
        values = rng.integers(-127, 128, size=(count, hd))
        if case == 6:
            keys[:] = 127 * np.sign(query[0])
        if case == 5:                                # a few tokens far ahead of the others
            keys[: count // 2] //= 40
        table = np.concatenate((shifts[0], shifts[1])).astype(np.uint8).view('<u4')
        source = np.clip(rng.normal(size=1024) * 2.0 ** rng.integers(0, 32, size=1024), -2**31, 2**31 - 1).astype(np.int64)
        source[:4] = -2**31, 2**31 - 1, 0, -1
        columns = np.resize(shifts[0], 1024)
        two = case % 3 != 1
        # Each case is loaded, run and checked on its own.
        image = [(query_at, words(query.reshape(-1))), (table_at, table), (source_at, words(source)),
                 (table_at + len(table), np.resize(shifts[0], 1024).astype(np.uint8).view('<u4'))]
        commands.append((1, query_at, output_at, table_at, count, int(two), len(beats), len(keys) * 2))
        beats += [row for row in keys] + [row for row in values]
        expected = [kv8.attend(q, keys, values, shifts[0], shifts[1]) for q in query[: 1 + two]]
        packed = kv8.pack(source, columns).view('<u4')
        commands[-1] += (len(checks), len(expected) * hd)
        checks += list(words(np.concatenate(expected)))
        size = int(rng.integers(1, 64)) * 16
        commands.append((0, source_at, packed_at, table_at + len(table), size, 0, 0, 0, len(checks), size // 4))
        checks += list(packed[: size // 4])
        commands[-2] += (image,)
        commands[-1] += ([],)
    loads = []
    with open(f'{args.prefix}.commands', 'w') as out:
        for *fields, image in commands:
            first = len(loads)
            for base, data in image:
                loads += [(base + i) << 32 | int(x) for i, x in enumerate(data)]
            out.write(' '.join(f'{x:x}' for x in (*fields, first, len(loads) - first)) + '\n')
    Path(f'{args.prefix}.loads').write_text('\n'.join(f'{x:x}' for x in loads) + '\n')
    Path(f'{args.prefix}.checks').write_text('\n'.join(f'{int(x):x}' for x in checks) + '\n')
    Path(f'{args.prefix}.beats').write_text(
        '\n'.join(np.asarray(row, dtype=np.int8)[::-1].tobytes().hex() for row in beats) + '\n')


if __name__ == '__main__':
    main()

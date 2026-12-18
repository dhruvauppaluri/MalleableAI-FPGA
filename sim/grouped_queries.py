"""Compare grouped and single-query schedules against identical dense models."""
from pathlib import Path
import sys
import re

from sim.checked_rtl import check_run

from sim.scaled_decoder_fixture import make_fixture
from tests.test_fabric_decode import _spec, synthetic_weights


def generate(prefix, tb):
    for group in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        spec = _spec(d_model=16, head_dim=8, n_heads=group*2, n_kv_heads=2,
                     d_ff=32, vocab=32, seq=64, seq_block_order=[1, 0])
        weights = synthetic_weights(spec)
        for shared in (True, False):
            spec['pair_queries'] = shared
            path = Path(f'{prefix}_{group}_{int(shared)}')
            make_fixture(path, spec, weights,
                         [i % 32 for i in range(33)], 2, stream_bytes=32,
                         seq_engine=True, capture_intermediates=True)


            output = check_run([tb, f'+decoder={path}', '+stall_mode=3'])
            reads, writes = map(int, re.search(r'^SEQ read_beats=(\d+) write_beats=(\d+)', output, re.M).groups())
            # 35 positions, two KV heads, one full beat per K and per V.
            streams = (group + 7) // 8 if shared else group
            if reads != 4 * sum(range(1, 36)) * streams or writes != 4 * 35:
                raise RuntimeError(f'unexpected KV traffic for {path}: {reads}, {writes}')
            cycles = sum(map(int, re.findall(r'^TOKEN step=\d+ cycles=(\d+)', output, re.M)))
            if shared:
                shared_reads, shared_cycles = reads, cycles
            else:
                print(f'PASS: G={group} single/grouped reads={reads}/{shared_reads} cycles={cycles}/{shared_cycles}')


if __name__ == '__main__':
    generate(sys.argv[1], sys.argv[2])

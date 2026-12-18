"""Matched FULL-layer trials under fixed stalls with one variable, key prefetch."""
from pathlib import Path
import re
import subprocess
import sys
from sim.scaled_decoder_fixture import make_fixture
from tests.test_fabric_decode import _spec, synthetic_weights


def compare(binary, root, ring=False):
    spec = _spec(n_layers=3, d_model=32, d_ff=64, n_heads=4, n_kv_heads=2,
                 head_dim=8, seq=20, vocab=32, qk_norm=True)
    weights = synthetic_weights(spec)
    readings = []
    totals = []
    for enable in (False, True):
        prefix = root / ('warm' if enable else 'cold')
        model = dict(spec, seq_prefetch=enable)
        program = make_fixture(prefix, model, weights, [1, 7, 11, 4], 12,
                               seq_engine=True, stream_bytes=32)
        hints = sum((w & 255) == 24 for w in program.commands)
        if hints != 24 * enable:
            raise AssertionError(f'unexpected {hints=}')
        print(prefix, hints, flush=True)
        run = subprocess.run([binary, '+decoder='+str(prefix), '+stall_mode=3'],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(run.stdout, end='')
        run.check_returncode()
        if re.search(r'%Fatal|%Error|^FATAL|^ERROR|^FAIL', run.stdout, re.M):
            raise AssertionError('simulator diagnostic')
        if 'PASS: RTL decoder verified' not in run.stdout:
            raise AssertionError('no reference checks')
        if ring:
            report = re.findall(r'^RING commands=(\d+) syncs=(\d+) host_wait_cycles=(\d+)', run.stdout, re.M)
            if len(report) != 1:
                raise AssertionError('missing ring counters')
            commands, syncs, wait = map(int, report[0])
            if commands != len(program.commands) or syncs != 13 or wait >= commands // 10:
                raise AssertionError(f'unexpected ring counters {report}')
        stats = re.findall(r'^SEQ read_beats=(\d+) write_beats=(\d+) starved_cycles=(\d+)', run.stdout, re.M)
        if len(stats) != 1:
            raise AssertionError('missing telemetry')
        if enable and not re.search(r'^HINT requests=24 simultaneous_stream_cycles=[1-9][0-9]*$', run.stdout, re.M):
            raise AssertionError('no projection overlap')
        cycles = re.findall(r'^TOKEN step=\d+ cycles=(\d+)', run.stdout, re.M)
        if len(cycles) != 13:
            raise AssertionError('missing synchronization counters')
        totals.append(sum(map(int, cycles)))
        readings.append(tuple(map(int, stats[0])))
    for suffix in ('.checks', '.memory'):
        if (root / ('cold'+suffix)).read_bytes() != (root / ('warm'+suffix)).read_bytes():
            raise AssertionError('mismatched input or reference')
    cold, warm = readings
    if cold[:2] != warm[:2] or warm[2] >= cold[2]:
        raise AssertionError(f'no improvement at equal traffic: {cold=} {warm=}')
    print(f'Cycle totals {totals[0]} -> {totals[1]}')
    print(f'PASS: sequence prefetch starved cycles {cold[2]} -> {warm[2]}')


if __name__ == '__main__':
    compare(sys.argv[1], Path(sys.argv[2]), '--ring' in sys.argv[3:])

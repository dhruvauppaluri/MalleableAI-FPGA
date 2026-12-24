"""Drive the simulated F2 design with the real card driver (compiler/f2_card.py).

The driver sees the same two windows as on the card. Each access becomes an OCL
or PCIS transaction in sim/f2_core_tb.sv, sent over a pair of pipes.
"""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from compiler.f2_card import Card, CardError, STATUS
from compiler.fabric import FabricConfig
from compiler.scaled_decoder import compile_scaled_decoder
from sim.check_transport import submit
from sim.scaled_decoder_fixture import apply_rings, reference_with_state
from tests.test_fabric_decode import _spec, synthetic_weights

BEAT, BURST = 64, 4096


class SimulatedWindows:
    def __init__(self, executable, *arguments):
        self._directory = TemporaryDirectory(prefix='f2-cosim-')
        prefix = Path(self._directory.name)/'host'
        for name in ('in', 'out'):
            os.mkfifo(f'{prefix}.{name}')
        self._log = open(Path(self._directory.name)/'log', 'w+')
        self._process = subprocess.Popen([str(Path(executable).resolve(strict=True)), f'+host={prefix}', *arguments],
                                         stdout=self._log, stderr=subprocess.STDOUT)
        self._to = open(f'{prefix}.in', 'w')
        self._from = open(f'{prefix}.out')

    def _failed(self):
        self._process.wait(timeout=30)
        self._log.seek(0)
        return RuntimeError(f'simulation stopped\n{self._log.read()[-1500:]}')

    def _send(self, text):
        try:
            self._to.write(text)
        except BrokenPipeError:
            raise self._failed() from None

    def _receive(self, lines):
        try:
            self._to.flush()
        except BrokenPipeError:
            raise self._failed() from None
        rows = [self._from.readline() for _ in range(lines)]
        if not all(row.endswith('\n') for row in rows):
            raise self._failed()
        return [int(row, 16) for row in rows]

    def register_read(self, offset):
        # The host polls far more slowly than the design runs.
        if offset == STATUS:
            self._send('t c8\n')
        self._send(f'r {offset:x}\n')
        return self._receive(1)[0]

    def register_write(self, offset, value):
        self._send(f'w {offset:x} {value:x}\n')

    def _bursts(self, address, size):
        end = address+size
        while address < end:
            stop = min(end, (address//BURST+1)*BURST)
            first = address//BEAT*BEAT
            yield address, stop, first, (stop-first+BEAT-1)//BEAT
            address = stop

    def memory_write(self, address, data):
        data = bytes(data)
        for start, stop, first, beats in self._bursts(address, len(data)):
            padded = bytes(start-first) + data[start-address:stop-address]
            padded += bytes(beats*BEAT-len(padded))
            enable = ((1 << stop-start)-1) << (start-first)
            rows = [f'W {first:x} {beats:x}']
            for i in range(beats):
                rows.append(f'{int.from_bytes(padded[BEAT*i:BEAT*(i+1)], "little"):x} '
                            f'{enable >> BEAT*i & (1 << BEAT)-1:x}')
            self._send('\n'.join(rows)+'\n')

    def memory_read(self, address, size):
        out = bytearray()
        for start, stop, first, beats in self._bursts(address, size):
            self._send(f'R {first:x} {beats:x}\n')
            raw = b''.join(row.to_bytes(BEAT, 'little') for row in self._receive(beats))
            out += raw[start-first:stop-first]
        return bytes(out)

    def close(self):
        if self._process.poll() is None:
            try:
                self._send('q\n')
                self._to.flush()
                self._process.wait(timeout=60)
            except (BrokenPipeError, RuntimeError, subprocess.TimeoutExpired):
                self._process.kill()
                self._process.wait()
        for stream in (self._to, self._from, self._log):
            try:
                stream.close()
            except BrokenPipeError:
                pass
        self._directory.cleanup()
        return self._process.returncode


def check(executable):
    spec = _spec(n_layers=2, d_model=16, d_ff=32, n_heads=4, n_kv_heads=2, head_dim=8, vocab=32, seq=64)
    weights = synthetic_weights(spec)
    config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
    windows = SimulatedWindows(executable, '+stall=1')
    try:
        # Two different programs on one open card: the second must see nothing of the first.
        with Card(windows, timeout=60) as card:
            for prompt, steps in (([1, 7, 11], 3), ([5, 2, 9, 30, 4], 2)):
                program = compile_scaled_decoder(spec, weights, prompt, steps, config, stream_bytes=card.stream_bytes,
                                                 seq_engine=True, capture_intermediates=True, telemetry=True)
                result = submit(card, program)
                expected = apply_rings(reference_with_state(spec, weights, prompt, steps), program.observations, spec)
                for name in program.observations:
                    if result.observations[name] != tuple(int(word) & 0xffffffff for word in expected[name]):
                        raise AssertionError(f'bad output {name}')
                if len(result.cycles) != program.prefill_syncs + steps or min(result.cycles) <= 0:
                    raise AssertionError(f'unexpected SYNC times {result.cycles}')
                for row, cycles in zip(result.counters, result.cycles):
                    if not 0 < row['busy_cycles'] <= row['cycles']:
                        raise AssertionError('invalid counters')
                print(f'PASS: card driver ran {len(program.commands)} commands and matched '
                      f'{sum(n for _, n in program.observations.values())} words; SYNC cycles {result.cycles}')
    finally:
        code = windows.close()
    if code:
        raise AssertionError(f'simulation exit {code}')

    windows = SimulatedWindows(executable, '+stall=1', '+hbm_fault_port=2', '+hbm_fault_after=50')
    try:
        with Card(windows, timeout=60) as card:
            try:
                submit(card, program)
            except CardError as error:
                print(f'PASS: card driver reported a memory fault: {error}')
            else:
                raise AssertionError('memory fault went unnoticed')
    finally:
        code = windows.close()
    if code:
        raise AssertionError(f'simulation exit {code}')


if __name__ == '__main__':
    check(sys.argv[1])

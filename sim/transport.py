"""Asynchronous RTL implementation of the decoder transport contract."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from compiler.codegen import COUNTER_NAMES
from compiler.decoder import DecoderProgram
from compiler.transport import Result
from sim.checked_rtl import FAILURE
from sim.v2_decoder_fixture import write_words


class Simulator:
    def __init__(self, executable, *, stall_mode=0, ring=False):
        if type(stall_mode) is not int or stall_mode not in range(4):
            raise ValueError('invalid stall mode')
        self.executable = Path(executable).resolve(strict=True)
        self.stall_mode = stall_mode
        self.ring = ring
        self._directory = TemporaryDirectory(prefix='v2-sim-')
        self._root = Path(self._directory.name)
        self._process = None
        self._state = 'empty'

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def load(self, program: DecoderProgram):
        if self._state != 'empty':
            raise RuntimeError('transport already used')
        commands = program.commands
        if (not commands or any(type(w) is not int or not 0 <= w < 1 << 128 for w in commands)
                or commands[-1] & 255 != 5):
            raise ValueError('expected unsigned commands ending in SYNC')
        syncs = sum(w & 255 == 5 for w in commands)
        self._observations = tuple(program.observations.items())
        self._ranges = [region for _, region in self._observations]
        if program.telemetry and len(program.telemetry) != syncs:
            raise ValueError('expected a counter snapshot per SYNC')
        self._ranges.extend((addr, 2 * len(COUNTER_NAMES)) for addr in program.telemetry)
        if not self._ranges or any(type(start) is not int or type(size) is not int or
                                   not 0 <= start < start + size <= len(program.memory)
                                   for start, size in self._ranges):
            raise ValueError('invalid collection ranges')
        self._counts = len(commands), syncs, len(self._ranges)
        write_words(self._root/'run.commands', commands, 32)
        bank = 1 << 28
        write_words(self._root/'run.memory', program.memory[:bank], 8)
        if len(program.memory) > bank:
            write_words(self._root/'run.high', program.memory[bank:], 8)
        write_words(self._root/'run.ranges', [(a << 32) | n for a, n in self._ranges], 16)
        write_words(self._root/'run.sizes', [len(commands), len(program.memory),
                                           len(self._ranges), program.scratch_words], 8)
        self._state = 'loaded'

    def execute(self):
        if self._state != 'loaded':
            raise RuntimeError('expected one loaded program')
        with (self._root/'log').open('wb') as log:
            self._process = subprocess.Popen(
                [str(self.executable), '+decoder=run', '+collect=output',
                 f'+stall_mode={self.stall_mode}'], cwd=self._root, stdout=log,
                stderr=subprocess.STDOUT)
        self._state = 'running'

    def poll(self):
        if self._state == 'complete':
            return True
        if self._state != 'running':
            raise RuntimeError('no running program')
        code = self._process.poll()
        if code is None:
            return False
        self._state = 'failed'
        log = (self._root/'log').read_text(errors='replace')
        reports = re.findall(r'^COLLECT commands=(\d+) syncs=(\d+) ranges=(\d+)$', log, re.M)
        tokens = re.findall(r'^TOKEN step=(\d+) cycles=(\d+) ', log, re.M)
        ring = re.findall(r'^RING commands=(\d+) syncs=(\d+) host_wait_cycles=\d+$', log, re.M)
        counts = tuple(map(str, self._counts))
        if (code or FAILURE.search(log) or reports != [counts]
                or ring != ([counts[:2]] if self.ring else [])
                or [int(i) for i, _ in tokens] != list(range(self._counts[1]))):
            raise RuntimeError(f'invalid RTL completion (exit {code})\n{log[-1200:]}')
        self._cycles = tuple(int(n) for _, n in tokens)
        self._state = 'complete'
        return True

    def collect(self):
        if not self.poll():
            raise RuntimeError('program still running')
        ranges = []
        with (self._root/'output').open(encoding='ascii') as stream:
            for _, size in self._ranges:
                words = []
                for _ in range(size):
                    line = stream.readline()
                    if not re.fullmatch(r'[0-9a-fA-F]{8}\n', line):
                        raise ValueError('invalid or truncated RTL result')
                    words.append(int(line, 16))
                ranges.append(tuple(words))
            if stream.read(1):
                raise ValueError('trailing RTL result')
        observations = {name: ranges[i] for i, (name, _) in enumerate(self._observations)}
        snapshots = tuple({name: row[2*i] | row[2*i+1] << 32 for i, name in enumerate(COUNTER_NAMES)}
                          for row in ranges[len(observations):])
        return Result(observations, snapshots, self._cycles)

    def close(self):
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._directory.cleanup()
        self._state = 'closed'

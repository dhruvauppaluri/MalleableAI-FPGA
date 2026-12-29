"""Run compiled decoder programs on the F2 design (rtl/f2, ADR-0017).

`Card` implements compiler.transport over two windows onto the FPGA: 32-bit
registers (OCL) and the 16 GB of HBM (PCIS). `PciWindows` maps those windows
from a loaded AFI; sim/f2_cosim.py provides the same two from RTL simulation.

Nothing here loads an AFI or calls AWS.
"""
from array import array
import fcntl
import mmap
import os
from pathlib import Path
import struct
import sys
import time

from .codegen import COUNTER_NAMES
from .command_ring import SLOT_BYTES, encode, publish_encoded
from .copied_guess import outcome as outcome_of, plan
from .decoder import DecoderProgram, TripleSteps
from .transport import Result

IDENTITY, INTERFACE_VERSIONS = 0x4D4C4132, (1, 2, 3, 4, 5, 6, 7)   # 3: byte key and value cache (ADR-0019); 4: two lanes, batched commands (ADR-0021, 0022); 5: two-stage head (ADR-0024); 6: all heads in one attend (ADR-0025); 7: three lanes (ADR-0027)
CLOCK_HZ = 250_000_000
HBM_BYTES = 1 << 34
PAGE = 4096
SYNC = 5
(ID, VERSION, SHAPE, SCRATCH_WORDS, LINK_TEST, CONTROL, STATUS, TAGS, RING_LOW, RING_HIGH, PRODUCER, CONSUMER,
 COMPLETIONS, SYNCS, PORT_ERRORS) = range(0, 0x3c, 4)
CYCLES, DOORBELL, STAMP_INDEX, STAMP = 0x40, 0x48, 0x50, 0x54
HBM_READY, IN_RESET, RING_FAULT, MEMORY_OPEN, COMMAND_ERROR, RANGE_ERROR, HBM_ERROR = (1 << i for i in range(7))
FAILED = RING_FAULT | COMMAND_ERROR | RANGE_ERROR | HBM_ERROR
STAMPS = 256


class CardError(RuntimeError):
    """The card reported a fault or did not respond as the design must."""


class PciWindows:
    """The two PCIe windows of one FPGA slot, given its AppPF PCI address.

    Needs an AFI of this design loaded and permission on the sysfs resource
    files. HBM is mapped write-combining, so stores leave as 64-byte bursts.
    A second program that opens the same card waits here until the first has closed it.
    """

    def __init__(self, address, *, root='/sys/bus/pci/devices', hbm_bytes=HBM_BYTES):
        base = Path(root)/address
        self._maps = []
        self._lock = os.open(base/'resource0', os.O_RDONLY)
        fcntl.flock(self._lock, fcntl.LOCK_EX)
        try:
            self._registers = self._map(base/'resource0', PAGE)
            self._memory = self._map(base/'resource4_wc', hbm_bytes)
        except BaseException:
            self.close()
            raise

    def _map(self, path, size):
        fd = os.open(path, os.O_RDWR | getattr(os, 'O_SYNC', 0))
        try:
            window = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self._maps.append(window)
        return window

    def register_read(self, offset):
        # One aligned 32-bit load: struct and slices may split the access.
        return memoryview(self._registers).cast('I')[offset//4]

    def register_write(self, offset, value):
        memoryview(self._registers).cast('I')[offset//4] = value

    def memory_write(self, address, data):
        self._memory[address:address+len(data)] = data

    def memory_read(self, address, size):
        return self._memory[address:address+size]

    def close(self):
        for window in self._maps:
            window.close()
        self._maps = []
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None


def _bytes(words):
    if isinstance(words, memoryview):
        if words.itemsize != 4:
            raise ValueError('expected 32-bit memory words')
        data = words.tobytes()
    else:
        data = array('I', words).tobytes()
    if sys.byteorder != 'little':
        raise RuntimeError('a little-endian host is required')
    return data


class Card:
    def __init__(self, windows, *, timeout=10.0, clock=time.monotonic):
        self.windows = windows
        self.timeout = timeout
        self._clock = clock
        self._state = 'empty'
        read = windows.register_read
        self.version = version = read(VERSION)
        if read(ID) != IDENTITY or version not in INTERFACE_VERSIONS:
            raise CardError(f'not this design: identity {read(ID):#x}, version {version}')
        for pattern in (0xA5A55A5A, 0x5A5AA5A5):
            windows.register_write(LINK_TEST, pattern)
            if read(LINK_TEST) != pattern:
                raise CardError('register link test failed')
        shape = read(SHAPE)
        self.lanes, self.stream_bytes, self.slots = shape & 0xffff, shape >> 16 & 0xff, 1 << (shape >> 24)
        if version > 1:
            self.stream_bytes = 1 << self.stream_bytes     # weight bytes a cycle, as a logarithm (ADR-0018)
        self.scratch_words = read(SCRATCH_WORDS)
        self._wait(lambda: read(STATUS) & HBM_READY, 'HBM did not become ready')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _wait(self, done, message):
        end = self._clock() + self.timeout
        while not done():
            if self._clock() > end:
                raise CardError(f'{message} (status {self.windows.register_read(STATUS):#x})')

    def reset(self):
        """Stop the core once its memory traffic has drained. HBM keeps its data."""
        self.windows.register_write(CONTROL, 1)
        self._wait(lambda: self.windows.register_read(STATUS) & IN_RESET, 'core reset did not take effect')

    def _store(self, address, data):
        """Write, then read back the end of every page. Pages live in different
        HBM channels, so one page's arrival says nothing about another's, and
        only a returned read proves that the core will see the new data."""
        windows, size = self.windows, len(data)
        windows.memory_write(address, data)
        start = address
        while start < address+size:
            stop = min(address+size, (start//PAGE+1)*PAGE)
            tail = max(start, (stop-1)//64*64)
            wanted = data[tail-address:stop-address]
            self._wait(lambda: windows.memory_read(tail, stop-tail) == wanted,
                       f'memory at {tail:#x} does not read back')
            start = stop

    def load(self, program: DecoderProgram):
        if self._state not in ('empty', 'complete'):
            raise RuntimeError('transport busy')
        commands = tuple(program.commands)
        if (not commands or any(type(w) is not int or not 0 <= w < 1 << 128 for w in commands)
                or commands[-1] & 255 != SYNC):
            raise ValueError('expected unsigned commands ending in SYNC')
        syncs = sum(w & 255 == SYNC for w in commands)
        if program.telemetry and len(program.telemetry) != syncs:
            raise ValueError('expected a counter snapshot per SYNC')
        words = len(program.memory)
        ranges = list(program.observations.values()) + [(a, 2*len(COUNTER_NAMES)) for a in program.telemetry]
        if not ranges or any(type(a) is not int or type(n) is not int or not 0 <= a < a+n <= words for a, n in ranges):
            raise ValueError('invalid collection ranges')
        if program.scratch_words > self.scratch_words:
            raise ValueError(f'program needs {program.scratch_words} scratch words, the card has {self.scratch_words}')
        ring = (4*words + PAGE-1)//PAGE*PAGE
        if ring + 32*self.slots > HBM_BYTES:
            raise ValueError('program does not fit in HBM')
        self.reset()
        started = self._clock()
        self._store(0, _bytes(program.memory))
        self.load_seconds = self._clock() - started
        self._program, self._encoded, self._count, self._syncs, self._ring = program, encode(commands), len(commands), syncs, ring
        self._state = 'loaded'

    def execute(self):
        if self._state != 'loaded':
            raise RuntimeError('expected one loaded program')
        write = self.windows.register_write
        write(RING_LOW, self._ring & 0xffffffff)
        write(RING_HIGH, self._ring >> 32)
        write(CONTROL, 0)
        self._wait(lambda: not self.windows.register_read(STATUS) & IN_RESET, 'core did not leave reset')
        self._producer = self._issued = 0
        self._stamps, self._unchecked = [], None
        self._state = 'running'
        self._publish()
        # Later refills move this stamp, so take the first one now.
        read = self.windows.register_read
        self._start = read(DOORBELL) | read(DOORBELL+4) << 32

    def _extend(self, parts, syncs=1, stamp=False):
        """Encoded commands with `syncs` SYNCs, one at their end, for a program that has run out of them. `stamp` notes when they started."""
        if self._state != 'complete':
            raise RuntimeError('the last commands are still running')
        # The card starts on the first commands while the rest is put together and written.
        most, self._issued = 64, 0
        self._encoded = parts[0] if len(parts) == 1 else parts[0] + parts[1][:max(0, SLOT_BYTES*most - len(parts[0]))]
        self._count += sum(map(len, parts)) // SLOT_BYTES
        self._syncs += syncs
        self._state = 'running'
        self._publish(most=most, idle=True)
        self._encoded = b''.join(parts)
        self._check_last()
        if stamp:
            read = self.windows.register_read
            self._start = read(DOORBELL) | read(DOORBELL+4) << 32
        self._publish()

    def generate(self, program, tokens, *, copied=None, rule=None, timeout=60.0):
        """Run a live program (ADR-0023) for `tokens` more tokens than the prompt's own.

        `copied`, a CopiedGuess of the prompt, may replace guesses of the network. Returns the
        generated tokens, the first of them picked by the prompt, a list of (position, guess was
        right, guess was copied) for every step, and the cycles of every SYNC interval. `rule`, a
        StepRule, chooses the kind of every step of three lanes in place of the fixed threshold.
        """
        live = program.live
        if live is None or tokens < 1:
            raise ValueError('expected a live program')
        if isinstance(live, TripleSteps):
            return self._generate_three(program, tokens, copied, rule, timeout)
        starts = [encode(part) for part in live.starts]
        steps = {position: encode(part) for position, part in live.steps.items()}
        self.load(program)
        self.execute()

        def outcome():
            end = self._clock() + timeout
            while not self.poll():
                if self._clock() > end:
                    raise CardError('the step did not finish')
            return struct.unpack('<4I', self.windows.memory_read(4*live.outcome, 16))
        row = outcome()
        token, guess = row[2:] if live.paired else row[:2]
        right, position = live.paired, min(steps)
        text, kinds, size = [token], [], 4*live.record_words
        if copied is not None:
            copied.add(token)
        while len(text) <= tokens:
            network = guess = live.words[guess]
            copy = None if copied is None else copied.find()
            if copy is not None and copied.better:
                guess = copy
                if copy != network:
                    record = live.records + copy*live.record_words
                    self._store(4*live.spare, _bytes(program.memory[record:record+live.record_words]))
                    self._store(4*live.outcome + (12 if right else 4), struct.pack('<I', len(live.words)))
            self._extend((starts[right], steps[position]))
            row = outcome()
            right = guess == row[0]
            picked = row[0::2] if right else row[:1]
            text += picked
            kinds.append((position, right, guess != network))
            if copied is not None:
                if copy is not None:
                    copied.score(network == row[0], copy == row[0])
                for token in picked:
                    copied.add(token)
            position += 1 + right
            guess = row[3] if right else row[1]
        return text, kinds, tuple(b-a for a, b in zip([self._start]+self._stamps, self._stamps))

    def _generate_three(self, program, tokens, copied, rule, timeout):
        """`generate` with three lanes (ADR-0027). A step is (position, tokens kept, kind, source of B, source of C)."""
        live = program.live
        starts = {key: encode(part) for key, part in live.starts.items()}
        steps = {key: encode(part) for key, part in live.steps.items()}
        self.load(program)
        self.execute()
        text, kinds, *_ = self._steps_of_three(program, starts, lambda position, kind, behind: steps[position, kind, behind],
                                               min(p for p, *_ in steps), tokens, copied, rule, timeout)
        return text, kinds, tuple(b-a for a, b in zip([self._start]+self._stamps, self._stamps))

    def _steps_of_three(self, program, starts, step, position, tokens, copied, rule, timeout, stop=(), ahead=None):
        """Generate from `position` once the prompt's commands run, until `tokens` more tokens than the prompt's own or one of `stop`.

        Returns the text, the steps, the next position, whether the cache place before it is free, and the positions
        whose places hold a later token: a step may leave the cache out of order there (ADR-0027).
        `ahead` makes the commands of a step before it is chosen: it is called for every step that may be next, while the card works.
        """
        live = program.live
        coming = [(position, 'chain', False), (position, 'fork', False)]

        def outcome():
            end = self._clock() + timeout
            if copied is not None and hasattr(copied, 'enter'):
                copied.enter()
            while not self.poll(later=True):
                if ahead is not None and coming:
                    ahead(*coming.pop())
                if self._clock() > end:
                    raise CardError('the step did not finish')
            # Two whole lines: they come sooner than the 84 bytes alone.
            return struct.unpack_from('<21I', self.windows.memory_read(4*live.outcome, 128))
        row, lane, behind = outcome(), 0, False
        size, text, kinds, loose = live.record_words, [row[0]], [], []
        if copied is not None:
            copied.add(row[0])
        while len(text) <= tokens and not any(token in stop for token in text[-3:]):
            best, other, lead = row[3+3*lane:6+3*lane]
            kind, *sources, second, third = plan(copied, live.words, live.lead, best, other, lead, row[12+3*lane], row[14+3*lane], rule)
            for source, token in zip(sources, (second, third)):
                if source.startswith('copy'):      # its embedding goes where the start of that name looks
                    record = live.records + token*size
                    self._store(4*(live.spare + size*(source == 'copy2')), _bytes(program.memory[record:record+size]))
            self._extend((starts[lane, sources[0], sources[1]], step(position, kind, behind)))
            coming[:] = [(position + kept, then, late) for kept, late in (((3, False), (2, False), (1, False)) if kind == 'chain' else ((2, True), (2, False), (1, False)))
                         for then in ('chain', 'fork')]
            network, copy = live.words[best], None if copied is None else copied.find()
            row = outcome()
            kept, lane = outcome_of(kind, row[:3], second, third)
            picked = (row[0],) if kept == 1 else (row[0], row[lane]) if kept == 2 else row[:3]
            kinds.append((position, kept, kind, *sources))
            text += picked
            if copied is not None:
                if copy is not None:
                    copied.score(network == row[0], copy == row[0])
                for token in picked:
                    copied.add(token)
            behind = kind == 'fork' and lane == 2
            position += kept
            if behind:
                loose.append(position)
        self._check_last()
        return text, kinds, position, behind, loose

    def _publish(self, most=None, idle=False):
        rest = memoryview(self._encoded)[SLOT_BYTES*self._issued:]
        if not rest:
            return
        step = publish_encoded(rest[:SLOT_BYTES*most] if most else rest, base=self._ring, slots=self.slots,
                               producer=self._producer, consumer=self._producer if idle else self.windows.register_read(CONSUMER))
        if not step.count:
            return
        for address, data in step.writes:
            self._store(address, data)
        self._producer = step.producer
        self._issued += step.count
        self.windows.register_write(PRODUCER, self._producer)

    def _note_stamps(self, done):
        # The card keeps the last 256 completion times.
        if done - len(self._stamps) > STAMPS:
            self._state = 'failed'
            raise CardError('SYNC completion times were overwritten before they were read')
        read = self.windows.register_read
        while len(self._stamps) < done:
            self.windows.register_write(STAMP_INDEX, len(self._stamps) % STAMPS)
            read(STAMP_INDEX)                      # the stamp follows the index by a cycle
            low = read(STAMP)
            self._stamps.append(low | read(STAMP+4) << 32)

    def _check_last(self):
        """What `poll(later=True)` left to do: the completion times, and that just the published commands completed."""
        if self._unchecked is None:
            return
        (syncs, count), self._unchecked, read = self._unchecked, None, self.windows.register_read
        self._note_stamps(syncs)
        more = read(COMPLETIONS) - count & 0xffffffff         # of the commands published since
        if more > self._count - count or read(STATUS) & FAILED:
            self._state = 'failed'
            raise CardError(f'{more} commands more than {count} completed, status {read(STATUS):#x}')

    def poll(self, later=False):
        """Whether everything published has ended. With `later`, the checks that need no answer before the next commands
        wait until these are on their way (`_extend`), or for `_check_last`."""
        if self._state == 'complete':
            self._check_last()
            return True
        if self._state != 'running':
            raise RuntimeError('no running program')
        read = self.windows.register_read
        status = read(STATUS)
        if status & FAILED or status & IN_RESET:
            self._state = 'failed'
            raise CardError(f'run failed: status {status:#x}, last tags {read(TAGS):#06x}, '
                            f'HBM ports {read(PORT_ERRORS):#x}, {read(COMPLETIONS)} of {self._count} commands')
        self._publish()
        done = read(SYNCS)
        if later and done == self._syncs:
            self._unchecked, self._state = (done, self._count), 'complete'
            return True
        self._note_stamps(done)
        if done < self._syncs:
            return False
        if done != self._syncs or read(COMPLETIONS) != self._count & 0xffffffff or read(STATUS) & FAILED:
            self._state = 'failed'
            raise CardError(f'{done} SYNCs and {read(COMPLETIONS)} commands completed, status {read(STATUS):#x}')
        self._state = 'complete'
        return True

    def collect(self):
        if not self.poll():
            raise RuntimeError('program still running')

        def words(start, size):
            return struct.unpack(f'<{size}I', self.windows.memory_read(4*start, 4*size))
        observations = {name: words(*region) for name, region in self._program.observations.items()}
        snapshots = []
        for address in self._program.telemetry:
            row = words(address, 2*len(COUNTER_NAMES))
            snapshots.append({name: row[2*i] | row[2*i+1] << 32 for i, name in enumerate(COUNTER_NAMES)})
        # The first interval starts when the first commands were published.
        cycles = tuple(b-a for a, b in zip([self._start]+self._stamps, self._stamps))
        return Result(observations, tuple(snapshots), cycles)

    def close(self):
        if self._state in ('running', 'failed'):
            self.reset()
        self._state = 'closed'

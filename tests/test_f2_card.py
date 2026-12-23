from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compiler import f2_card as f2
from compiler.decoder import DecoderProgram


class FakeCard:
    """Registers, memory and a ring that completes commands without computing."""
    def __init__(self, memory=1 << 20, slots_log2=2, speed=3):
        self.regs = {f2.ID: f2.IDENTITY, f2.VERSION: 1, f2.SHAPE: slots_log2 << 24 | 128 << 16 | 8,
                     f2.SCRATCH_WORDS: 64, f2.STATUS: f2.HBM_READY | f2.IN_RESET}
        self.memory = bytearray(memory)
        self.slots, self.speed = 1 << slots_log2, speed
        self.seen, self.stamps, self.lost_page, self.fault_at = [], [], None, None

    def register_read(self, offset):
        r = self.regs
        if offset == f2.STATUS and not r[offset] & f2.IN_RESET:
            for _ in range(self.speed):
                consumer = r.get(f2.CONSUMER, 0)
                if consumer == r.get(f2.PRODUCER, 0):
                    break
                at = (r[f2.RING_HIGH] << 32 | r[f2.RING_LOW]) + 32*(consumer % self.slots)
                command = int.from_bytes(self.memory[at:at+32], 'little')
                self.seen.append(command)
                if self.fault_at == len(self.seen):
                    r[f2.STATUS] |= f2.COMMAND_ERROR
                if command & 255 == 5:
                    self.stamps.append((1 << 32) + 100*len(self.seen))
                r[f2.CONSUMER] = (consumer+1) % (2*self.slots)
                r[f2.COMPLETIONS], r[f2.SYNCS] = len(self.seen), len(self.stamps)
        if offset in (f2.STAMP, f2.STAMP+4):
            return self.stamps[r[f2.STAMP_INDEX]] >> (32 if offset > f2.STAMP else 0) & 0xffffffff
        return r.get(offset, 0)

    def register_write(self, offset, value):
        self.regs[offset] = value
        if offset == f2.PRODUCER:
            self.regs[f2.DOORBELL] = 40 + len(self.seen)
        if offset == f2.CONTROL:
            self.regs[f2.STATUS] = f2.HBM_READY | (f2.IN_RESET if value & 1 else 0)
            self.regs.update({f2.CONSUMER: 0, f2.PRODUCER: 0, f2.COMPLETIONS: 0, f2.SYNCS: 0})
            if value & 1:
                self.seen, self.stamps = [], []

    def memory_write(self, address, data):
        for i, byte in enumerate(data):
            if (address+i)//4096 != self.lost_page:
                self.memory[address+i] = byte

    def memory_read(self, address, size):
        return bytes(self.memory[address:address+size])


class CardTests(unittest.TestCase):
    commands = tuple((i << 32) | (5 if i % 4 == 3 else 1) for i in range(24))
    program = DecoderProgram(commands, tuple(range(3000)), {'value': (1020, 8)}, 64)

    def open(self, fake):
        return f2.Card(fake, timeout=0.05)

    def test_runs_and_collects(self):
        fake = FakeCard()
        with self.open(fake) as card:
            for _ in range(2):
                card.load(self.program)
                with self.assertRaises(RuntimeError):
                    card.collect()
                card.execute()
                while not card.poll():
                    pass
                result = card.collect()
                self.assertEqual(tuple(fake.seen), self.commands)
                self.assertEqual(result.observations, {'value': tuple(range(1020, 1028))})
                self.assertEqual(result.cycles, ((1 << 32) + 360,) + (400,)*5)

    def test_refuses_what_cannot_run(self):
        with self.open(FakeCard()) as card:
            for change in (dict(commands=(1,)), dict(observations={}), dict(observations={'x': (2999, 2)}),
                           dict(scratch_words=65), dict(telemetry=(0,))):
                fields = dict(commands=self.commands, memory=self.program.memory,
                              observations=self.program.observations, scratch_words=1) | change
                with self.assertRaises(ValueError):
                    card.load(DecoderProgram(**fields))

    def test_reports_faults(self):
        fake = FakeCard()
        fake.regs[f2.ID] = 0xffffffff
        with self.assertRaisesRegex(f2.CardError, 'not this design'):
            self.open(fake)
        fake = FakeCard()
        fake.regs[f2.STATUS] = f2.IN_RESET
        with self.assertRaisesRegex(f2.CardError, 'HBM'):
            self.open(fake)
        fake = FakeCard()
        fake.lost_page = 1
        with self.open(fake) as card, self.assertRaisesRegex(f2.CardError, 'read back'):
            card.load(self.program)
        fake = FakeCard()
        fake.fault_at = 10
        with self.open(fake) as card:
            card.load(self.program)
            card.execute()
            with self.assertRaisesRegex(f2.CardError, 'run failed'):
                while not card.poll():
                    pass

    def test_pci_windows(self):
        with TemporaryDirectory() as root:
            base = Path(root)/'0000:34:00.0'
            base.mkdir()
            (base/'resource0').write_bytes(bytes(4096))
            (base/'resource4_wc').write_bytes(bytes(65536))
            windows = f2.PciWindows('0000:34:00.0', root=root, hbm_bytes=65536)
            windows.register_write(f2.PRODUCER, 0xfedcba98)
            windows.memory_write(4100, b'weights')
            self.assertEqual(windows.register_read(f2.PRODUCER), 0xfedcba98)
            self.assertEqual(windows.memory_read(4099, 9), b'\0weights\0')
            windows.close()
            self.assertEqual((base/'resource0').read_bytes()[f2.PRODUCER:][:4], bytes.fromhex('98badcfe'))


if __name__ == '__main__':
    unittest.main()

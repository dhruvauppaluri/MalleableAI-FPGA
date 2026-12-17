import random
import unittest
from compiler.command_ring import publish


class CommandRingTests(unittest.TestCase):
    def test_wrap_and_full(self):
        rng = random.Random(49)
        base = 2**34 - 2048
        memory = bytearray(2048)
        commands = [rng.getrandbits(128) for _ in range(5000)]
        sent = fetched = 0
        while fetched < len(commands):
            batch = publish(commands[sent:sent+100], base=base, slots=64,
                            producer=sent%128, consumer=fetched%128)
            self.assertLessEqual(len(batch.writes), 2)
            for addr, data in batch.writes:
                self.assertTrue(base <= addr < addr + len(data) <= 2**34)
                memory[addr-base:addr-base+len(data)] = data
            sent += batch.count
            self.assertEqual(batch.producer, sent%128)
            self.assertLessEqual(sent-fetched, 64)
            for _ in range(min(sent-fetched, rng.randrange(40))):
                start = 32*(fetched%64)
                self.assertEqual(int.from_bytes(memory[start:start+32], 'little'), commands[fetched])
                fetched += 1

    def test_rejection(self):
        options = dict(base=0, slots=64, producer=0, consumer=0)
        for change in (dict(slots=3), dict(base=1), dict(base=2**34-32),
                       dict(consumer=1), dict(producer=65)):
            with self.assertRaises(ValueError):
                publish([0], **(options | change))
        with self.assertRaises(ValueError):
            publish([1<<128], **options)
        self.assertEqual(publish([1], **(options | dict(producer=64))).writes, ())

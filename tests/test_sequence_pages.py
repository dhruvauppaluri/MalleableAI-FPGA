import random
import unittest
from collections import Counter

from sim.sequence_pages import SequencePages


class PageTests(unittest.TestCase):
    def test_interleaved(self):
        rng = random.Random(312)
        for window in (None, 1, 7, 16, 29):
            m = SequencePages(2048, 5, window)
            m.open(0)
            expected = {0: ()}
            for i in range(1000):
                key = rng.choice(list(expected))
                op = rng.randrange(6)
                if op == 0 and len(expected) < 5:
                    m.copy(key, i + 1)
                    expected[i + 1] = expected[key]
                elif op == 1 and len(expected) > 1:
                    m.close(key)
                    del expected[key]
                elif op == 2:
                    m.spill(key)
                    with self.assertRaises(ValueError):
                        m.read(key)
                    m.restore(key)
                else:
                    proposed = expected[key]
                    for _ in range(rng.randint(1, 8)):
                        value = rng.randbytes(16)
                        m.append(key, value)
                        proposed = (proposed + (value,))[-(window or 100000):]
                        self.assertEqual(m.read(key), proposed)
                    if op == 3:
                        m.rollback(key)
                    else:
                        m.commit(key)
                        expected[key] = proposed
                for k, history in expected.items():
                    self.assertEqual(m.read(k), history)
                self.assertEqual(m.refs, Counter(p for s in m.sequences.values() for p in s.pages))
                self.assertEqual(len(m.free) + len(m.memory), 2048)
                self.assertTrue(set(m.free).isdisjoint(m.memory))

    def test_exhaustion(self):
        m = SequencePages(1, 1)
        m.open(0)
        m.append(0, b'a')
        m.commit(0)
        m.copy(0, 1)
        m.spill(0)
        with self.assertRaises(BufferError):
            m.restore(0)
        m.append(1, b'b')
        with self.assertRaises(BufferError):
            m.commit(1)
        m.rollback(1)
        self.assertEqual(m.read(1), (b'a',))
        m.close(1)
        m.restore(0)
        self.assertEqual(m.read(0), (b'a',))

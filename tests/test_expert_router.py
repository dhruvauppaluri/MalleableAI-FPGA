import unittest
import numpy as np
from sim.expert_router import mix, route

TABLE = np.rint(np.exp(-np.arange(4097) / 256) * (1 << 30)).astype(np.int64)


class ExpertRouting(unittest.TestCase):
    def test_rank_before_rounding(self):
        self.assertEqual(route([4, 5, 5], 2, TABLE), [(1, 1 << 30), (2, 1 << 30)])
        self.assertEqual(route([2**31-1, -2**31], 2, TABLE)[1], (1, TABLE[-1]))

    def test_mix(self):
        self.assertEqual(mix([0, 1, 1], 2, TABLE, {1: [-1, 1], 2: [0, 0]}), [-1, 1])
        row = [-2**31, 2**31-1]
        self.assertEqual(mix([1]*128, 128, TABLE, [row]*128), row)

    def test_invalid(self):
        for k in (0, 3):
            with self.assertRaises(ValueError):
                route([0, 1], k, TABLE)
        with self.assertRaises(OverflowError):
            route([2**31], 1, TABLE)
        with self.assertRaises(ValueError):
            mix([1, 1], 2, TABLE, [[2], []])

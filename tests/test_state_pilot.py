import unittest
import numpy as np
from sim.state_pilot import Q, ONE, conv3, recurrent


class StatePilotTests(unittest.TestCase):
    def test_signed_ties_and_shadow(self):
        slot = np.zeros((2, 2), dtype=np.int64)
        out, shadow = conv3(slot, [1, -1], [[0, 0], [0, 0], [ONE//2]*2])
        np.testing.assert_array_equal(out, [1, -1])
        np.testing.assert_array_equal(shadow, [[0, 0], [1, -1]])
        np.testing.assert_array_equal(slot, 0)

    def test_extreme_state(self):
        for f in (16, 30):
            start = np.zeros((1, 1), dtype=np.int64)
            out, new = recurrent(start, [Q], [Q], [-Q], ONE, ONE, f)
            self.assertEqual(int(out[0]), -Q)
            self.assertEqual(int(new[0, 0]), -(1<<f))
            self.assertEqual(int(start[0, 0]), 0)
            out, _ = recurrent(new, [Q], [Q], [Q], ONE//2, 0, f)
            self.assertEqual(int(out[0]), -Q//2)
        with self.assertRaises(OverflowError):
            recurrent([[0]], [Q], [2*Q], [2**31-1], ONE, ONE, 16)
        with self.assertRaises(ValueError):
            recurrent([[0]], [Q], [Q], [Q], ONE+1, ONE, 16)

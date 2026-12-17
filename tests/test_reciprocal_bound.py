"""Rational worst-case bounds for every supported quotient width."""
import unittest
from fractions import Fraction


class ReciprocalBound(unittest.TestCase):
    def test_single_correction(self):
        for qb in range(7, 34):
            scale = 1 << (qb + 4)
            # With D in [k/512,(k+1)/512), the largest seed error is
            # at the lower endpoint. The inverse is rounded toward zero.
            worst = Fraction(0)
            for k in range(256, 512):
                seed = (scale * 512) // (k + 1)
                self.assertLess(seed, 2 * scale)
                self.assertLessEqual((k + 1) * seed, 512 * scale)
                worst = max(worst, 1 - Fraction(k * seed, 512 * scale))
            for _ in range(0 if qb <= 7 else 2 if qb <= 17 else 3):
                worst = worst * worst + Fraction(3, scale)
            self.assertLess(worst * (1 << qb), 1, f'QB={qb}')

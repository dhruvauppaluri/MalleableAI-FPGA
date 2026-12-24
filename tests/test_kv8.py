"""The byte key and value cache (ADR-0019) against exact arithmetic."""
from fractions import Fraction
import math
import unittest

import numpy as np

from compiler import kv8
from compiler.scaled_integer import ScaledIntegerDecoder
from tests.test_fabric_decode import _spec, synthetic_weights


class ByteCacheTest(unittest.TestCase):
    def test_pack_rounds_half_away_and_saturates(self):
        words = [0, 7, 8, -8, -7, 24, 127 * 16, 2**31 - 1, -2**31]
        self.assertEqual(kv8.pack(words, [4] * 9).tolist(), [0, 0, 1, -1, 0, 2, 127, 127, -127])
        with self.assertRaises(ValueError):
            kv8.pack([1], [kv8.MAX_SHIFT + 1])

    def test_attention_is_close_to_real_softmax(self):
        rng = np.random.default_rng(3)
        for count in (1, 5, 200):
            query = (rng.normal(size=32) * 65536 * 2).astype(np.int64)
            shifts = rng.integers(8, 12, size=(2, 32))
            keys, values = rng.integers(-127, 128, size=(2, count, 32))
            got = kv8.attend(query, keys, values, *shifts) / 65536
            scores = (keys * 2.0**shifts[0]) @ query / 65536**2 / math.sqrt(32)
            weights = np.exp(scores - scores.max())
            want = weights @ (values * 2.0**shifts[1]) / weights.sum() / 65536
            self.assertLess(np.abs(got - want).max(), 0.02 * np.abs(want).max())

    def test_single_token_returns_its_value(self):
        value = np.arange(-64, 64)
        got = kv8.attend(np.full(128, 1000), np.ones((1, 128), int), value[None], [3] * 128, [10] * 128)
        self.assertEqual(got.tolist(), (value * 1024).tolist())

    def test_score_factor(self):
        for size in (16, 32, 64, 128, 256):
            factor = kv8.score_factor(size)
            self.assertLessEqual(abs(Fraction(factor)**2 * size - 2**40), 2**41 * size // factor)

    def test_decoder_keeps_bytes(self):
        spec = _spec(seq=4)
        shape = (spec['n_layers'], 2, spec['n_kv_heads'], spec['head_dim'])
        model = ScaledIntegerDecoder(dict(spec, kv_shifts=np.full(shape, 12)), synthetic_weights(spec))
        model.step(1)
        self.assertEqual(model.cache[0][0][0].dtype, np.int8)
        with self.assertRaises(ValueError):
            ScaledIntegerDecoder(dict(spec, kv_shifts=np.zeros((1, 2))), synthetic_weights(spec))


if __name__ == '__main__':
    unittest.main()

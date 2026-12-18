"""Guard the packed tied format, scratch alias rules and context bounds."""
import unittest
import numpy as np

from compiler.codegen import emit_hardware_v1
from compiler.isa import Instr
from compiler.scaled_decoder import tied_corrections
from compiler.scaled_integer import ScaledIntegerDecoder
from tests.test_fabric_decode import _spec, synthetic_weights


class LocalQwenTests(unittest.TestCase):
    def test_tied_rows(self):
        rows = np.array([[-127, 127, -1, 0], [127, -127, 0, 10]], dtype=np.int8)
        scales = np.array([8192, 200 << 14])
        step = np.array([1, 200])
        delta = np.array([[-128, 127, -1, 0], [1, 2, 3, 4]])
        embedding = rows * step[:, None] + delta
        packed = tied_corrections(embedding, rows, scales)
        np.testing.assert_array_equal(packed[:, 0], step)
        np.testing.assert_array_equal(packed[:, 1:].copy().view(np.int8), delta)
        for col, change in ((0, -1), (1, 1)):
            bad = embedding.copy()
            bad[0, col] += change
            with self.assertRaises(ValueError):
                tied_corrections(bad, rows, scales)

    def test_head_gather_bounds(self):
        index = Instr('DMA_LOAD', 'index', dict(address=0, local=0, words=1))
        def program(address, count, limit):
            op = Instr('HEAD_GATHER', 'head', dict(address=address, local=1,
                                                   words=count, index=0, limit=limit))
            return emit_hardware_v1([index, op])
        self.assertEqual(program(2**32-352, 8, 9)[1] & 255, 19)
        for params in [(2**32-320, 8, 9), (4, 8, 1), (32, 7, 1), (0, 8, 0)]:
            with self.assertRaises(ValueError):
                program(*params)

    def test_residual_exact_in_place_only(self):
        load = Instr('DMA_LOAD', 'x', dict(address=0, local=0, words=20))
        def program(output):
            op = Instr('VECTOR_OP', 'res', dict(op='scaled_residual', source=0,
                                                output=output, count=8, auxiliary=12))
            return emit_hardware_v1([load, op])
        program(0)
        for destination in (1, 7, 8, 12):
            with self.assertRaises(ValueError):
                program(destination)

    def test_context_endpoints(self):
        for cap in (4096, 8192, 16384, 32768):
            spec = _spec(score_words=cap, seq=cap)
            weights = synthetic_weights(spec)
            model = ScaledIntegerDecoder(spec, weights)
            q = np.zeros(4, dtype=np.int64)
            keys = np.zeros((cap + 1, 4), dtype=np.int64)
            values = np.tile([2**31-1, -2**31, 0, -1], (cap + 1, 1))
            np.testing.assert_array_equal(model.attention(q, keys[:cap], values[:cap]), values[0])
            with self.assertRaises(ValueError):
                model.attention(q, keys, values)
            with self.assertRaises(ValueError):
                ScaledIntegerDecoder(dict(spec, seq=cap+1), weights)

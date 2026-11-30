import unittest
import numpy as np
from compiler.scaled_integer import divide_round


class ScaledIntegerTests(unittest.TestCase):
    def test_signed_ties(self):
        np.testing.assert_array_equal(divide_round([-5, -3, -1, 0, 1, 3, 5], 2),
                                      [-3, -2, -1, 0, 1, 2, 3])

    def test_scale_metadata_requires_initialized_nonoverlapping_storage(self):
        from compiler.codegen import emit_hardware_v1
        from compiler.isa import Instr
        load = Instr('DMA_LOAD', 'data', dict(address=0, local=0, words=9))
        meta = dict(op='scaled_requantize', source=0, output=12, count=4, auxiliary=4, extra=8)
        instruction = Instr('VECTOR_OP', 'scale', meta)
        words = emit_hardware_v1([load, instruction])
        self.assertEqual((words[1] >> 16) & 255, 10)
        with self.assertRaises(ValueError):
            emit_hardware_v1([instruction])
        with self.assertRaises(ValueError):
            emit_hardware_v1([load, Instr('VECTOR_OP', 'scale', {**meta, 'output': 4})])

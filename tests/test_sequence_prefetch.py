import unittest

from compiler.codegen import emit_hardware_v1
from compiler.fabric import FabricConfig
from compiler.isa import Instr
from compiler.scaled_decoder import compile_scaled_decoder
from tests.test_fabric_decode import _spec, synthetic_weights


class SequencePrefetchTests(unittest.TestCase):
    def test_reserved_fields_and_range(self):
        for fields in ({'layer': 0, 'beats': 0}, {'layer': 0, 'beats': 9},
                       {'layer': -1, 'beats': 1}, {'layer': 1, 'beats': 1, 'head': 1}):
            with self.assertRaises(ValueError):
                emit_hardware_v1([Instr('SEQ_PREFETCH', 'hint', fields)])
        word, = emit_hardware_v1([Instr('SEQ_PREFETCH', 'hint', dict(layer=2, beats=8))])
        self.assertEqual(word, 0x08020018)

    def test_skip_window_and_first_batch(self):
        spec = _spec(n_layers=3, d_model=32, d_ff=64, n_heads=4, head_dim=8,
                     n_kv_heads=2, seq=6, vocab=32, seq_prefetch=True,
                     layer_types=['full_attention', 'sliding_attention', 'full_attention'],
                     sliding_window=4)
        weights = synthetic_weights(spec)
        config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
        def program(enabled):
            return compile_scaled_decoder(dict(spec, seq_prefetch=enabled), weights, [1, 2, 3, 4],
                                          2, config, stream_bytes=32, seq_engine=True)
        cold, warm = program(False), program(True)
        hints = [i for i,w in enumerate(warm.commands) if w & 255 == 24]
        self.assertEqual([warm.commands[i] >> 16 for i in hints], [0x402, 0x502])
        self.assertTrue(all(warm.commands[i+1] & 255 == 15 for i in hints))
        self.assertEqual(cold.memory, warm.memory)
        self.assertEqual(cold.observations, warm.observations)

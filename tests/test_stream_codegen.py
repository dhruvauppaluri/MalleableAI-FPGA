"""Encodings and lowering for STREAM_GEMV, DMA_GATHER and COUNTER_SNAPSHOT."""
import unittest

from compiler.codegen import COUNTER_NAMES, emit_hardware_v1
from compiler.fabric import FabricConfig
from compiler.isa import Instr
from compiler.scaled_decoder import compile_scaled_decoder
from tests.test_fabric_decode import _spec, synthetic_weights


def _load(base, words):
    return Instr('DMA_LOAD', 'x', {'address': 0, 'local': base, 'words': words})


class StreamEncodingTests(unittest.TestCase):
    def test_stream_gemv_fields(self):
        program = emit_hardware_v1([
            _load(0, 30),
            Instr('STREAM_GEMV', 'w', {'address': 0x1000, 'activation': 0, 'output': 64,
                                       'rows': 5, 'columns': 37, 'tokens': 3}),
        ], local_words=256)
        word = program[1]
        self.assertEqual(word & 0xff, 12)
        self.assertEqual((word >> 16) & 0xffffffff, 0x1000)
        self.assertEqual((word >> 48) & 0xffff, 0)
        self.assertEqual((word >> 64) & 0xffff, 64)
        self.assertEqual((word >> 80) & 0xffff, 5)
        self.assertEqual((word >> 96) & 0xffff, 37)
        self.assertEqual((word >> 112) & 0xff, 3)

    def test_stream_gemv_rejects_misaligned_and_uninitialized(self):
        with self.assertRaises(ValueError):
            emit_hardware_v1([_load(0, 10), Instr('STREAM_GEMV', 'w', {
                'address': 0x1004, 'activation': 0, 'output': 64, 'rows': 5,
                'columns': 37, 'tokens': 1})], local_words=256)
        with self.assertRaises(ValueError):
            emit_hardware_v1([Instr('STREAM_GEMV', 'w', {
                'address': 0x1000, 'activation': 0, 'output': 64, 'rows': 5,
                'columns': 37, 'tokens': 1})], local_words=256)
        with self.assertRaises(ValueError):
            emit_hardware_v1([_load(0, 50), Instr('STREAM_GEMV', 'w', {
                'address': 0x1000, 'activation': 0, 'output': 64, 'rows': 5,
                'columns': 37, 'tokens': 5})], local_words=256)

    def test_fused_stream_fields(self):
        program = emit_hardware_v1([
            _load(0, 30), _load(40, 3),
            Instr('STREAM_GEMV_Q16', 'w', {'address': 0x6000, 'activation': 0, 'output': 64,
                                           'rows': 10, 'columns': 37, 'step': 40, 'tokens': 3}),
        ], local_words=256)
        word = program[2]
        self.assertEqual(word & 0xff, 15)
        self.assertEqual((word >> 16) & 0xffffffff, 0x6000 | 2)
        self.assertEqual((word >> 112) & 0xffff, 40)
        with self.assertRaises(ValueError):   # steps not initialised
            emit_hardware_v1([_load(0, 30), Instr('STREAM_GEMV_Q16', 'w', {
                'address': 0x6000, 'activation': 0, 'output': 64, 'rows': 10,
                'columns': 37, 'step': 40, 'tokens': 3})], local_words=256)

    def test_gather_and_snapshot(self):
        program = emit_hardware_v1([
            _load(2, 1),
            Instr('DMA_GATHER', 'e', {'address': 0x3000, 'local': 10, 'words': 6,
                                      'index': 2, 'limit': 4}),
            Instr('COUNTER_SNAPSHOT', 'c', {'local': 100}),
        ], local_words=256)
        self.assertEqual(program[1] & 0xff, 13)
        self.assertEqual((program[1] >> 80) & 0xffff, 2)
        self.assertEqual((program[1] >> 96) & 0xffff, 4)
        self.assertEqual(program[2], 14 | (2 << 8) | (100 << 48))
        with self.assertRaises(ValueError):
            emit_hardware_v1([Instr('DMA_GATHER', 'e', {'address': 0, 'local': 10, 'words': 6,
                                                         'index': 2, 'limit': 4})])
        self.assertEqual(len(COUNTER_NAMES), 12)


class StreamLoweringTests(unittest.TestCase):
    def test_streaming_removes_weights_and_embedding_from_scratch(self):
        spec = _spec(n_layers=2, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8,
                     d_ff=32, vocab=64, seq=4)
        weights = synthetic_weights(spec)
        config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
        staged = compile_scaled_decoder(spec, weights, (1, 2), 1, config)
        streamed = compile_scaled_decoder(spec, weights, (1, 2), 1, config,
                                          stream_bytes=32, telemetry=True)
        opcodes = [word & 0xff for word in streamed.commands]
        self.assertNotIn(3, opcodes)            # no column-array GEMV
        self.assertIn(15, opcodes)              # fused STREAM_GEMV_Q16 by default
        self.assertNotIn(12, opcodes)
        vector_subtypes = {(word >> 16) & 0xff for word in streamed.commands if word & 0xff == 7}
        self.assertNotIn(10, vector_subtypes)   # no separate requantise pass
        unfused = compile_scaled_decoder(spec, weights, (1, 2), 1, config, stream_bytes=32,
                                         fuse_scales=False)
        unfused_ops = [word & 0xff for word in unfused.commands]
        self.assertIn(12, unfused_ops)
        self.assertNotIn(15, unfused_ops)
        single = compile_scaled_decoder(spec, weights, (1, 2), 1, config, stream_bytes=32,
                                        prefill_batch=1)
        self.assertLess(single.scratch_words, unfused.scratch_words)
        self.assertLess(single.scratch_words, staged.scratch_words - 64 * 16)
        # Two prompt tokens share each weight pass when batched.
        batched_passes = [w & 0xff for w in streamed.commands].count(15)
        single_passes = [w & 0xff for w in single.commands].count(15)
        self.assertLess(batched_passes, single_passes)
        self.assertEqual(streamed.prefill_syncs, 1)
        self.assertEqual(single.prefill_syncs, 2)
        self.assertEqual(opcodes.count(13), 3)  # one gather per position
        self.assertEqual(opcodes.count(14), 2)  # one snapshot per batch / decode step
        self.assertEqual(len(streamed.telemetry), 2)
        with self.assertRaises(ValueError):
            compile_scaled_decoder(spec, weights, (1,), 0, config, stream_bytes=24)


if __name__ == '__main__':
    unittest.main()

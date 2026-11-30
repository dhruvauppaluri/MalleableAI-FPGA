"""Compiler checks for scaled AXI decoder descriptors and observations."""

from collections import Counter
import unittest

from compiler.codegen import emit_hardware_v1
from compiler.fabric import FabricConfig
from compiler.isa import Instr
from compiler.scaled_decoder import compile_scaled_decoder
from sim.scaled_decoder_fixture import reference
from tests.test_fabric_decode import _spec, synthetic_weights


class ScaledDecoderTests(unittest.TestCase):
    def setUp(self):
        self.spec = _spec(n_layers=1, d_model=16, n_heads=2, n_kv_heads=1,
                          head_dim=8, d_ff=19, vocab=32, seq=4)
        self.weights = synthetic_weights(self.spec)
        self.config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')

    def compile(self, spec=None, weights=None, prompt=(1, 7), decode_steps=1, **kwargs):
        return compile_scaled_decoder(self.spec if spec is None else spec,
                                      self.weights if weights is None else weights,
                                      prompt, decode_steps, self.config, **kwargs)

    def test_projection_trace_and_external_kv(self):
        program = self.compile(capture_intermediates=True)
        expected = reference(self.spec, self.weights, (1, 7), 1)
        self.assertEqual(set(program.observations), set(expected))
        lengths = {name: count for name, (_, count) in program.observations.items()}
        self.assertEqual(lengths, {name: len(values) for name, values in expected.items()})
        for suffix in ('.packed_input', '.activation_step', '.accumulator'):
            self.assertEqual(sum(name.endswith(suffix) for name in lengths), 3 * 8)
        self.assertEqual(lengths['t0.model.layers.0.mlp.down_proj.weight.packed_input'], 5)
        self.assertEqual(lengths['cache0.keys'], 3 * 8)
        self.assertEqual(lengths['cache0.values'], 3 * 8)

        descriptions = Counter((word & 255, (word >> 16) & 255)
                               for word in program.commands if word & 255 in (7, 8))
        self.assertEqual(descriptions[(8, 16)], 3 * 2)
        self.assertEqual(descriptions[(7, 11)], 3 * 5)
        self.assertEqual(descriptions[(7, 10)], 3 * 8)
        exponential_dma, = [word for word in program.commands
                            if word & 255 == 2 and (word >> 64) & 65535 == 4097]
        self.assertEqual({(word >> 104) & 65535 for word in program.commands if word & 255 == 8},
                         {(exponential_dma >> 48) & 65535})
        for word in program.commands:
            if word & 255 == 8:
                self.assertEqual(word >> 120, 0)

        production = self.compile()
        self.assertEqual(set(production.observations),
                         {name for name in expected if name.endswith(('.token', '.lm_head.weight'))
                          or name.startswith('cache')})

    def test_unsupportable_shape_and_capacity_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unsupported scaled decoder shape'):
            self.compile(spec={**self.spec, 'head_dim': 16})
        with self.assertRaisesRegex(ValueError, 'KV capacity'):
            self.compile(decode_steps=3)
        with self.assertRaisesRegex(ValueError, 'invalid prompt'):
            self.compile(prompt=(self.spec['vocab'],))
        with self.assertRaisesRegex(ValueError, 'cover the entire sequence'):
            self.compile(step_configs=[self.config])
        # Each DMA region has a 16-bit count. Embedding 4096x16 needs 65,536.
        spec = {**self.spec, 'vocab': 4096}
        with self.assertRaisesRegex(ValueError, 'command capacity'):
            self.compile(spec=spec, weights=synthetic_weights(spec))
        # Individually valid embedding and LM-head regions cannot fit together.
        spec = {**self.spec, 'vocab': 3700}
        with self.assertRaisesRegex(ValueError, 'scratchpad capacity'):
            self.compile(spec=spec, weights=synthetic_weights(spec))

    def test_configuration_updates_follow_completed_tokens(self):
        compact = FabricConfig(active_columns=2, active_lanes=8, exec_mode='gemv')
        program = self.compile(step_configs=[self.config, compact, self.config])
        opcodes = [word & 255 for word in program.commands]
        updates = [index for index, opcode in enumerate(opcodes) if opcode == 1]
        self.assertEqual(len(updates), 3)
        self.assertEqual(updates[0], 0)
        self.assertEqual([opcodes[index - 1] for index in updates[1:]], [5, 5])

    def test_quantize_rejects_overlapping_outputs_and_uninitialized_source(self):
        load = Instr('DMA_LOAD', 'input', {'address': 0, 'local': 0, 'words': 5})
        valid = dict(op='scaled_quantize', source=0, output=5, count=5, auxiliary=7)
        emit_hardware_v1([load, Instr('VECTOR_OP', 'quantize', valid),
                          Instr('DMA_STORE', 'packed_and_step', dict(address=32, local=5, words=3))])
        for overrides in (dict(auxiliary=6), dict(auxiliary=4), dict(output=4), dict(count=6)):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, 'dependencies'):
                emit_hardware_v1([load, Instr('VECTOR_OP', 'quantize', valid | overrides)])

    def test_attention_requires_table_and_initialization(self):
        load = Instr('DMA_LOAD', 'inputs', dict(address=0, local=0, words=24))
        lookup = Instr('DMA_LOAD', 'exp', dict(address=96, local=32, words=4097))
        valid = dict(op='scaled_attention', source=0, output=24, count=1,
                     auxiliary=8, extra=16, table=32)
        command = Instr('ATTENTION', 'head', valid)
        word = emit_hardware_v1([load, lookup, command], local_words=5000, head_dim=8)[-1]
        self.assertEqual(word & 255, 8)
        self.assertEqual(word >> 16 & 255, 16)
        self.assertEqual(word >> 104, 32)
        with self.assertRaisesRegex(ValueError, 'dependencies'):
            emit_hardware_v1([load, command], local_words=5000, head_dim=8)
        with self.assertRaisesRegex(ValueError, 'hardware fields'):
            emit_hardware_v1([load, lookup, Instr('ATTENTION', 'head',
                             {name: value for name, value in valid.items() if name != 'table'})],
                             local_words=5000, head_dim=8)
        with self.assertRaisesRegex(ValueError, 'shape'):
            emit_hardware_v1([load, lookup, Instr('ATTENTION', 'head', valid | {'count': 4097})],
                             local_words=5000, head_dim=8)


if __name__ == '__main__':
    unittest.main()

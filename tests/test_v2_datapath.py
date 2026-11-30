import unittest
from verification.integer_ops import (
    clamp_i8, residual, rmsnorm, rope_pair, streaming_attention,
    block_scaled_dot, dma_overlap, isqrt,
)
from compiler.frontend import from_transformer_spec
from compiler.scheduling import compile_model
from compiler.fabric import FabricConfig
from compiler.cost_model import estimate


class IntegerOpsTests(unittest.TestCase):
    def test_residual_and_rope(self):
        self.assertEqual(residual([127, -128], [1, -1]), [127, -128])
        y0, y1 = rope_pair(10, -4, 23170, 23170)
        self.assertEqual((y0, y1), (
            clamp_i8((10 * 23170 - (-4) * 23170) >> 15),
            clamp_i8((-4 * 23170 + 10 * 23170) >> 15),
        ))

    def test_rmsnorm_matches_isqrt_contract(self):
        xs = [-4, -3, -2, -1, 0, 1, 2, 3]
        rms = isqrt(sum(x * x for x in xs) // len(xs)) or 1
        self.assertEqual(rmsnorm(xs), [clamp_i8(x * 256 // rms) for x in xs])

    def test_streaming_attention_skips_masked_tokens(self):
        q = [1, 2, 3, 4]
        keys = [[1, 0, 0, 0], [9, 9, 9, 9], [0, 1, 0, 0]]
        values = [[3, 0, 0, 0], [7, 7, 7, 7], [0, 5, 0, 0]]
        masked = streaming_attention(q, keys, values, causal=[True, False, True])
        unmasked = streaming_attention(q, [keys[0], keys[2]], [values[0], values[2]])
        self.assertEqual(masked, unmasked)
        self.assertNotEqual(masked, streaming_attention(q, keys, values))

    def test_block_scale_is_not_a_single_final_shift(self):
        partials = [100, 1]
        scales = [256, 1]
        naive = (sum(partials) * 128) >> 8
        self.assertNotEqual(block_scaled_dot(partials, scales), naive)
        self.assertEqual(block_scaled_dot(partials, scales), 100)

    def test_double_buffer_hides_fill_latency(self):
        serial = dma_overlap(8, 10, 10, depth=1)
        ping = dma_overlap(8, 10, 10, depth=2)
        self.assertLess(ping['cycles'], serial['cycles'])
        self.assertGreater(ping['overlap_cycles'], serial['overlap_cycles'])
        self.assertLess(ping['overlap_percent'], 1.0)

    def test_compiler_marks_streaming_attention_tiles(self):
        spec = dict(family='llama', n_layers=1, d_model=64, n_heads=4, n_kv_heads=2,
                    head_dim=16, d_ff=128, vocab=32, seq=512, batch=1, phase='decode')
        graph = from_transformer_spec(spec)
        cfg = FabricConfig(exec_mode='gemv', active_columns=2, active_lanes=8)
        schedule = compile_model(graph, cfg)
        attn = [i for i in schedule if i.op == 'ATTENTION']
        self.assertTrue(attn)
        self.assertTrue(attn[0].meta.get('streaming'))
        self.assertEqual(attn[0].meta.get('tile'), 64)
        cost = estimate(schedule, cfg)
        self.assertGreater(cost['overlap_cycles'], 0)
        self.assertEqual(cost['method'], 'analytical-roofline-v2')


if __name__ == '__main__':
    unittest.main()

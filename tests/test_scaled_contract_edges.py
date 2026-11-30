"""Boundary tests for the opt-in scaled integer reference."""
import unittest
from unittest.mock import patch
import numpy as np

from compiler.scaled_integer import Q, ScaledIntegerDecoder, divide_round


class ScaledContractEdgeTests(unittest.TestCase):
    def test_signed_rounding_is_symmetric_at_halfway_points(self):
        values = np.arange(-17, 18, dtype=np.int64)
        np.testing.assert_array_equal(divide_round(values, 2),
                                      np.sign(values) * ((np.abs(values) + 1) // 2))

    def test_supported_head_dimensions_run_a_complete_reference_step(self):
        for head_dim in (4, 8):
            with self.subTest(head_dim=head_dim):
                heads = 1
                d_model = heads * head_dim
                d_ff = 2 * d_model
                vocab = 3
                spec = {'d_model': d_model, 'd_ff': d_ff, 'vocab': vocab,
                        'n_layers': 1, 'n_heads': heads, 'n_kv_heads': 1,
                        'head_dim': head_dim, 'seq': 2, 'rope_theta': 10000.0}
                prefix = 'model.layers.0.'
                weights = {
                    'model.embed_tokens.weight': np.zeros((vocab, d_model)),
                    'model.norm.weight': np.ones(d_model),
                    'lm_head.weight': np.zeros((vocab, d_model)),
                    prefix + 'input_layernorm.weight': np.ones(d_model),
                    prefix + 'post_attention_layernorm.weight': np.ones(d_model),
                    prefix + 'self_attn.q_proj.weight': np.zeros((d_model, d_model)),
                    prefix + 'self_attn.k_proj.weight': np.zeros((head_dim, d_model)),
                    prefix + 'self_attn.v_proj.weight': np.zeros((head_dim, d_model)),
                    prefix + 'self_attn.o_proj.weight': np.zeros((d_model, d_model)),
                    prefix + 'mlp.gate_proj.weight': np.zeros((d_ff, d_model)),
                    prefix + 'mlp.up_proj.weight': np.zeros((d_ff, d_model)),
                    prefix + 'mlp.down_proj.weight': np.zeros((d_model, d_ff)),
                }
                decoder = ScaledIntegerDecoder(spec, weights)
                logits, layers = decoder.step(0)
                self.assertEqual(logits.shape, (vocab,))
                self.assertEqual(len(layers), 1)
                self.assertEqual(layers[0].shape, (d_model,))
                self.assertEqual(decoder.position, 1)

    def test_projection_rejects_q16_output_overflow(self):
        decoder = ScaledIntegerDecoder.__new__(ScaledIntegerDecoder)
        decoder.matrices = {'m': (np.array([[1]], dtype=np.int64),
                                  np.array([1 << 30], dtype=np.int64))}
        decoder.trace = {}
        # The dot product and rescale fit their hardware intermediate types, but
        # the resulting Q16 value is outside the documented signed INT32 range.
        with self.assertRaises(OverflowError):
            decoder.project('m', np.array([1 << 31], dtype=np.int64))

    def test_record_copies_trace_and_enforces_signed_int32(self):
        decoder = ScaledIntegerDecoder.__new__(ScaledIntegerDecoder)
        decoder.trace = {}
        value = np.array([Q, -Q], dtype=np.int64)
        recorded = decoder.record('x', value)
        value[0] = 0
        self.assertEqual(int(decoder.trace['x'][0]), Q)
        self.assertEqual(int(recorded[0]), 0)  # record returns its input view
        with self.assertRaises(OverflowError):
            decoder.record('overflow', np.array([1 << 31], dtype=np.int64))

    def test_attention_handles_single_key_and_value_exactly(self):
        decoder = ScaledIntegerDecoder.__new__(ScaledIntegerDecoder)
        decoder.attention_scale = 1 << 30
        decoder.exponential = np.full(4097, 1 << 30, dtype=np.int64)
        result = decoder.attention(np.array([Q, 2 * Q]),
                                   np.array([[Q, 0]], dtype=np.int64),
                                   np.array([[3 * Q, -2 * Q]], dtype=np.int64))
        np.testing.assert_array_equal(result, [3 * Q, -2 * Q])


    def test_divide_round_rejects_nonpositive_divisors(self):
        with self.assertRaises(ValueError):
            divide_round([1], 0)
        with self.assertRaises(ValueError):
            divide_round([1], -2)

    def test_divide_round_handles_int64_min_without_abs_overflow(self):
        value = np.array([-(1 << 63)], dtype=np.int64)
        self.assertEqual(int(divide_round(value, 2)[0]), -(1 << 62))

    def test_constructor_rejects_nonfinite_weight_values(self):
        spec = {'n_layers': 0, 'seq': 2, 'head_dim': 2, 'rope_theta': 1.0}
        with self.assertRaises((ValueError, OverflowError)):
            ScaledIntegerDecoder(spec, {'bad': np.array([[np.nan]])})

    def test_constructor_rejects_invalid_gqa_head_relationship(self):
        spec = {'n_layers': 0, 'seq': 2, 'head_dim': 2, 'rope_theta': 1.0,
                'n_heads': 3, 'n_kv_heads': 2}
        with self.assertRaises(ValueError):
            ScaledIntegerDecoder(spec, {})

    def test_step_rejects_non_integer_token(self):
        decoder = ScaledIntegerDecoder.__new__(ScaledIntegerDecoder)
        decoder.spec = {'vocab': 4, 'seq': 2}
        decoder.position = 0
        decoder.constants = {'model.embed_tokens.weight': np.zeros((4, 1), dtype=np.int64)}
        for token in (1.5, True):
            with self.subTest(token=token):
                with self.assertRaises((TypeError, ValueError)):
                    decoder.step(token)

    def test_rope_rejects_q16_result_overflow(self):
        decoder = ScaledIntegerDecoder.__new__(ScaledIntegerDecoder)
        decoder.spec = {'seq': 2, 'head_dim': 2}
        decoder.position = 1
        coefficient = round((2 ** -0.5) * (1 << 30))
        decoder.cosine = np.array([[1 << 30], [coefficient]], dtype=np.int64)
        decoder.sine = np.array([[0], [coefficient]], dtype=np.int64)
        with self.assertRaises(OverflowError):
            decoder.rope(np.array([2147483647, 2147483647], dtype=np.int64))

    def test_attention_equal_weights_do_not_overflow_weighted_sum(self):
        decoder = ScaledIntegerDecoder.__new__(ScaledIntegerDecoder)
        decoder.attention_scale = 1 << 30
        decoder.exponential = np.full(4097, 1 << 30, dtype=np.int64)
        count = 4096
        query = np.array([0], dtype=np.int64)
        keys = np.zeros((count, 2), dtype=np.int64)
        query = np.array([0, 0], dtype=np.int64)
        values = np.full((count, 2), (1 << 31) - 1, dtype=np.int64)
        result = decoder.attention(query, keys, values)
        np.testing.assert_array_equal(result, [(1 << 31) - 1, (1 << 31) - 1])

    def test_norm_uses_wide_mean_square_and_checks_result(self):
        decoder = ScaledIntegerDecoder.__new__(ScaledIntegerDecoder)
        decoder.constants = {'gain': np.full(4, 1 << 40, dtype=np.int64)}
        decoder.epsilon = 0
        decoder.trace = {}
        # Square accumulation exceeds signed INT64, while Python's integer
        # mean-square path can calculate it exactly. The eventual normalized
        # output is out of Q16/INT32 range and must be reported, not wrapped.
        with self.assertRaises(OverflowError):
            decoder.norm(np.full(4, (1 << 31) - 1, dtype=np.int64), 'gain')

    def test_step_failure_does_not_leave_partial_kv_append(self):
        decoder = ScaledIntegerDecoder.__new__(ScaledIntegerDecoder)
        decoder.spec = {'vocab': 4, 'seq': 2, 'n_layers': 1, 'head_dim': 4,
                        'n_heads': 1, 'n_kv_heads': 1}
        decoder.position = 0
        decoder.cache = [([], [])]
        decoder.constants = {'model.embed_tokens.weight': np.zeros((4, 4), dtype=np.int64)}
        decoder.trace = {}
        decoder.projection_trace = {}
        decoder.rope = lambda value: value
        calls = iter((np.zeros(4, dtype=np.int64), np.ones(4, dtype=np.int64)))
        def project(name, value):
            try:
                return next(calls)
            except StopIteration:
                raise RuntimeError('injected value-projection failure')
        decoder.project = project
        decoder.norm = lambda value, name: value
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            decoder.step(0)
        self.assertEqual(decoder.cache, [([], [])])


if __name__ == '__main__':
    unittest.main()

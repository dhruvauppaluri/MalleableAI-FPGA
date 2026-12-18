"""Independent checks for Qwen3 weight layout and the tiled head ABI."""
import unittest

import numpy as np

from compiler.codegen import emit_hardware_v1, seq_geometry
from compiler.isa import Instr
from compiler.scaled_integer import ScaledIntegerDecoder, validate_model
from tests.test_fabric_decode import _spec, synthetic_weights


class QwenScaledTests(unittest.TestCase):
    def test_sequence_geometry(self):
        self.assertEqual(seq_geometry(8, 128, 1, 12), 0x0c018008)
        self.assertEqual(seq_geometry(8, 256, 0, 0), 0x00040008)
        self.assertEqual(seq_geometry(8, 256, 1, 12), 0x0c050008)
        for dim in (0, 257):
            with self.assertRaises(ValueError):
                seq_geometry(8, dim, 0, 0)

    def test_half_split_float_attention(self):
        spec = _spec(d_model=12, n_heads=4, n_kv_heads=2, head_dim=8, qk_norm=True,
                     rope_layout='half_split')
        original = synthetic_weights(spec)
        packed = validate_model(spec, original)
        x = np.random.default_rng(42).normal(size=(5, 12))
        angle = np.arange(5)[:, None, None] / spec['rope_theta'] ** (np.arange(4) / 4)
        c, s = np.cos(angle), np.sin(angle)

        def logits(weights, adjacent):
            prefix = 'model.layers.0.self_attn.'

            def project(axis):
                return x @ np.asarray(weights[prefix + axis + '_proj.weight']).T

            def rotate(axis):
                a = project(axis).reshape(5, -1, 8)
                a /= np.sqrt(np.mean(a ** 2, axis=-1, keepdims=True) + 1e-6)
                a *= weights[prefix + axis + '_norm.weight']
                if adjacent:
                    lo, hi = a[..., ::2], a[..., 1::2]
                    return np.stack((lo*c - hi*s, hi*c + lo*s), axis=-1).reshape(a.shape)
                lo, hi = np.split(a, 2, axis=-1)
                return np.concatenate((lo*c - hi*s, hi*c + lo*s), axis=-1)

            q = rotate('q')
            k = rotate('k').repeat(2, axis=1)
            v = project('v').reshape(5, 2, 8).repeat(2, axis=1)
            scores = np.einsum('thd,shd->ths', q, k) / np.sqrt(8)
            scores = np.where(np.tri(5)[:, None, :], scores, -np.inf)
            probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            context = np.einsum('ths,shd->thd', probs, v).reshape(5, 32)
            hidden = context @ np.asarray(weights[prefix + 'o_proj.weight']).T
            return hidden @ np.asarray(weights['lm_head.weight']).T

        np.testing.assert_allclose(logits(original, False), logits(packed, True), atol=1e-13, rtol=1e-13)

    def test_tied_checkpoint_without_head(self):
        spec = _spec(tie_word_embeddings=True)
        weights = synthetic_weights(spec)
        with self.assertRaisesRegex(ValueError, 'tied output'):
            ScaledIntegerDecoder(spec, weights)
        del weights['lm_head.weight']
        tied = ScaledIntegerDecoder(spec, weights)
        weights['lm_head.weight'] = weights['model.embed_tokens.weight']
        explicit = ScaledIntegerDecoder(dict(spec, tie_word_embeddings=False), weights)
        for token in (2, 3, 1):
            np.testing.assert_array_equal(tied.step(token)[0], explicit.step(token)[0])

    def test_wide_gather_and_argmax_fields(self):
        load = Instr('DMA_LOAD', 'input', dict(address=0, local=0, words=8))
        gather = Instr('DMA_GATHER', 'token', dict(address=32, local=8, words=4, index=0, limit=262144))
        def argmax(offset, slot):
            return Instr('VECTOR_OP', 'max', dict(op='argmax', source=0, output=12,
                                                  count=8, offset=offset, slot=slot))
        words = emit_hardware_v1([load, gather, argmax(151928, 3)])
        self.assertEqual(words[1] >> 96, 262144)
        self.assertEqual(words[2] >> 72, (3 << 32) | 151928)
        for invalid in (argmax(1 << 32, 0), argmax(0, 4), argmax((1 << 32) - 7, 1)):
            with self.assertRaises(ValueError):
                emit_hardware_v1([load, invalid])

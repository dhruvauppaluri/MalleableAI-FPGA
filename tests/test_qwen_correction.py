"""Independent checks for the optional Q16 recovery path and mixed layers."""
import unittest
from pathlib import Path
import tempfile
import shutil
import subprocess

import numpy as np

from compiler.codegen import emit_hardware_v1, lane_counter_names
from compiler.isa import Instr
from compiler.scaled_integer import ScaledIntegerDecoder, Q, validate_model
from sim.native_projection import native_projection
from tests.test_fabric_decode import _spec, synthetic_weights


class CorrectionTests(unittest.TestCase):
    def test_partial_rotary(self):
        spec = _spec(head_dim=256, qk_norm=True, rope_layout='half_split',
                     partial_rotary_factor=.25)
        w = synthetic_weights(spec)
        model = ScaledIntegerDecoder(spec, w)
        model.position = 3
        name = 'model.layers.0.self_attn.q_proj.weight'
        permuted = validate_model(spec, w)[name]
        for base in (0, 256):
            for i in range(256):
                source = i if i >= 64 else i // 2 + 32 * (i % 2)
                np.testing.assert_array_equal(permuted[base+i], w[name][base+source])
        x = np.arange(512) * 100
        y = model.rope(x)
        np.testing.assert_array_equal(y.reshape(2, 256)[:, 64:], x.reshape(2, 256)[:, 64:])
        self.assertEqual(model.sine[3, 16], round(np.sin(.03) * 2**30))
        for factor in (0, .1, .5 / 256, 1.5, True):
            with self.assertRaises(ValueError):
                validate_model(dict(spec, partial_rotary_factor=factor), w)

    def test_float_folds_leave_tied_output_unscaled(self):
        spec = _spec(embedding_scale=3., norm_gain_offset=1., tie_word_embeddings=True)
        weights = synthetic_weights(spec)
        del weights['lm_head.weight']
        converted = validate_model(spec, weights)
        table = np.asarray(weights['model.embed_tokens.weight'])
        np.testing.assert_array_equal(converted['lm_head.weight'], table)
        np.testing.assert_array_equal(converted['model.embed_tokens.weight'], 3 * table)
        x = table[2]
        rms = x / np.sqrt(np.mean(x*x) + 1e-6)
        np.testing.assert_allclose(rms * converted['model.norm.weight'],
                                   rms + rms * weights['model.norm.weight'])

    def test_two_bases_and_gelu(self):
        spec = _spec(n_layers=2, layer_rope_theta=[10000., 1000000.], activation='geglu')
        decoder = ScaledIntegerDecoder(spec, synthetic_weights(spec))
        self.assertNotEqual(decoder.rotary[0][1][1, 1], decoder.rotary[1][1][1, 1])
        grid = np.arange(-4096, 4097) / 256
        output = decoder.swiglu((grid * Q).astype(np.int64), np.full(len(grid), Q))
        expected = .5 * grid * (1 + np.tanh(np.sqrt(2 / np.pi) * (grid + .044715 * grid**3)))
        np.testing.assert_allclose(output / Q, expected, atol=0.00014, rtol=0)
        for bases in ([1], [1, 0], [1, np.nan]):
            with self.assertRaises(ValueError):
                ScaledIntegerDecoder(dict(spec, layer_rope_theta=bases), synthetic_weights(spec))

    def test_lane_snapshot_bounds(self):
        self.assertEqual(len(lane_counter_names(32)), 34)
        def snapshot(lanes):
            return Instr('COUNTER_SNAPSHOT', 'lanes', dict(local=4, hbm_lanes=lanes))
        self.assertEqual((emit_hardware_v1([snapshot(32)], local_words=72)[0] >> 16) & 63, 32)
        with self.assertRaises(ValueError):
            emit_hardware_v1([snapshot(32)], local_words=71)
        with self.assertRaises(ValueError):
            emit_hardware_v1([snapshot(3)])

    def test_paired_query_validates_both_regions(self):
        load = Instr('DMA_LOAD', 'data', dict(address=0, local=0, words=4120))
        fields = dict(layer=0, head=0, query=4097, output=4105, table=0, positions=1, pair=1)
        def emit(**changes):
            return emit_hardware_v1([load, Instr('SEQ_ATTEND', 'q', fields | changes)],
                                    local_words=4120, head_dim=4)
        self.assertEqual(emit()[-1] >> 112, 1)
        for changes in (dict(query=4109), dict(output=4113), dict(output=4101), dict(pair=2)):
            with self.assertRaises(ValueError):
                emit(**changes)

    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler unavailable')
    def test_native_restoration_and_corrected_traces(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'dot.so'
            subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC',
                            'sim/qwen_dot.cpp', '-o', path], check=True)
            fast = native_projection(path)
            spec = _spec(n_layers=2, d_model=33, n_heads=4, n_kv_heads=2, head_dim=16, d_ff=63,
                         qk_norm=True, residual_projection=True, rope_layout='half_split')
            weights = synthetic_weights(spec)
            a, b = (ScaledIntegerDecoder(spec, weights) for _ in range(2))
            b.native_projection = fast
            for token in (1, 3, 4, 7):
                a.step(token)
                b.step(token)
                for name, value in a.trace.items():
                    np.testing.assert_array_equal(value, b.trace[name])
            # A product that exceeds 64 bits must be rejected at Q16 output.
            with self.assertRaises(OverflowError):
                fast(np.full((1, 4096), 127, np.int8), np.array([2**31-1], np.int64),
                     np.full(4096, -127, np.int64), 2**24)

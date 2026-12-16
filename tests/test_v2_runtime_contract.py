"""generate() must run the accepted scaled INT8 contract or refuse explicitly."""
import unittest

import numpy as np

from malleable.llm.runtime import scaled_engine
from tests.test_fabric_decode import _spec, synthetic_weights


def _arrays(weights):
    return {name: np.asarray(value, dtype=np.float64) for name, value in weights.items()}


class ScaledRuntimeContractTests(unittest.TestCase):
    def test_supported_llama_shape_runs_scaled_decoder(self):
        spec = _spec(n_layers=1, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=32, vocab=32)
        engine = scaled_engine(spec, _arrays(synthetic_weights(spec)), 'int8')
        logits, _ = engine.step(3)
        self.assertEqual(len(logits), 32)

    def test_qwen_class_shapes_are_refused_with_reason(self):
        spec = _spec(family='qwen', n_layers=1, d_model=16, n_heads=2, n_kv_heads=1,
                     head_dim=8, d_ff=32, vocab=32)
        with self.assertRaisesRegex(ValueError, 'scaled INT8 contract'):
            scaled_engine(spec, _arrays(synthetic_weights(spec)), 'int8')
        too_wide = _spec(n_layers=1, d_model=512, n_heads=2, n_kv_heads=1, head_dim=256,
                         d_ff=32, vocab=32)
        with self.assertRaisesRegex(ValueError, 'scaled INT8 contract'):
            scaled_engine(too_wide, _arrays(synthetic_weights(too_wide)), 'int8')

    def test_head_dim_128_runs_scaled_decoder(self):
        # Head dimensions 4-128 are in the contract (wide-head RTL fixtures are bit-exact).
        wide = _spec(n_layers=1, d_model=256, n_heads=2, n_kv_heads=1, head_dim=128,
                     d_ff=32, vocab=32)
        logits, _ = scaled_engine(wide, _arrays(synthetic_weights(wide)), 'int8').step(3)
        self.assertEqual(len(logits), 32)

    def test_int4_has_no_accepted_contract(self):
        spec = _spec(n_layers=1, d_model=16, n_heads=2, n_kv_heads=1, head_dim=8, d_ff=32, vocab=32)
        with self.assertRaisesRegex(ValueError, 'no accepted V2 execution contract'):
            scaled_engine(spec, _arrays(synthetic_weights(spec)), 'int4')


if __name__ == '__main__':
    unittest.main()

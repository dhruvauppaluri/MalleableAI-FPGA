"""The cache shifts lie in the order in which the decoder keeps its channels."""
import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers')
from compiler.scaled_integer import ScaledIntegerDecoder  # noqa: E402
from tests.test_fabric_decode import _spec, synthetic_weights  # noqa: E402
from tools.calibrate_kv8 import shifts_of  # noqa: E402


def test_values_keep_their_order_and_keys_do_not():
    spec = _spec(n_layers=1, d_model=64, n_heads=2, n_kv_heads=2, head_dim=32)
    spec.update(rope_layout='half_split')
    weights = synthetic_weights(spec)
    # Channel c of the checkpoint is 2^(c mod 13) times larger than channel 0.
    size = 2.0 ** (np.arange(64) % 32 % 13)
    names = [f'model.layers.0.self_attn.{x}_proj.weight' for x in 'kv']
    for name in names:
        weights[name] = np.sign(np.array(weights[name]) + 1e-9) * size[:, None] / 64
    peaks = np.stack([size.reshape(2, 32)] * 2)[None]
    shifts = shifts_of(peaks, (1.0, 1.0))
    decoder = ScaledIntegerDecoder(spec, weights)
    for part, name in enumerate(names):
        rows = decoder.matrices[name][1].reshape(2, 32).astype(float)        # one scale a row follows its size
        np.testing.assert_array_equal(np.rint(np.log2(rows / rows[0, 0])), shifts[0, part] - int(shifts[0, part, 0, 0]))

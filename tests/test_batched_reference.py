"""The batched reference gives the numbers of ScaledIntegerDecoder, bit for bit."""
import shutil
import sys

import numpy as np
import pytest

from compiler.scaled_integer import ScaledIntegerDecoder, split_feed_forward
from sim.scaled_decoder_fixture import byte_cache
from tests.test_fabric_decode import _spec, synthetic_weights

torch = pytest.importorskip('torch')
if shutil.which('c++') is None:
    pytest.skip('needs a C++ compiler', allow_module_level=True)
from sim.batched_reference import BatchedReference, library  # noqa: E402

# sim/batched.cpp uses the threads of macOS. A mark and not a skip on import, which unittest would report as an error.
pytestmark = pytest.mark.skipif(sys.platform != 'darwin', reason='sim/batched.cpp builds on macOS only')


def small_model(seed, two_stage):
    """Two layers, more hidden columns than one exact float32 sum takes, and a byte cache."""
    random = np.random.default_rng(seed + 100)
    spec = _spec(n_layers=2, d_model=64, d_ff=1100, n_heads=4, n_kv_heads=2, head_dim=32, vocab=128, seq=32)
    spec.update(qk_norm=True, residual_projection=True, weight_correction=False, compact_tied=True,
                tie_word_embeddings=True)
    weights = synthetic_weights(spec)
    weights.pop('lm_head.weight', None)
    weights = {name: np.array(value) * (4 if '_proj' in name else 1) + random.normal(size=np.shape(value)) * 0.02
               for name, value in weights.items()}
    byte_cache(spec, weights, random.integers(0, 128, size=6).tolist(), 6)
    if two_stage:
        spec['head_basis'] = np.linalg.qr(random.normal(size=(64, 64)))[0][:, :40] @ random.normal(size=(40, 256)) / 16
    return spec, weights


@pytest.fixture(scope='module')
def lib(tmp_path_factory):
    return library(tmp_path_factory.mktemp('batched') / 'batched.so')


@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('two_stage', (False, True))
@pytest.mark.parametrize('two_images', (False, True))
@pytest.mark.parametrize('byte_words', (True, False))
def test_equals_the_decoder(lib, seed, two_stage, two_images, byte_words):
    random = np.random.default_rng(seed)
    spec, weights = small_model(seed, two_stage)
    spec['weight_correction'] = two_images
    if not byte_words:
        spec['kv_shifts'] = None
    texts = [random.integers(0, spec['vocab'], size=n).tolist() for n in (9, 1, 14)]
    expected = []
    for text in texts:
        model, rows = ScaledIntegerDecoder(spec, weights), []
        for token in text:
            logits, _ = model.step(token)
            rows.append((np.array(model.trace['model.norm.weight']), model.token, np.array(logits)))
        expected.append(rows)
    batched = BatchedReference(spec, weights, lib, sequences=3)
    # The same tokens in uneven parts, so that some positions come together and some alone.
    first = batched.forward({i: text[:5] for i, text in enumerate(texts)})
    rest = [batched.forward({i: texts[i][5:]}) for i in (2, 0)]
    states = [np.concatenate((first[:5], rest[1])), first[5:6], np.concatenate((first[6:], rest[0]))]
    for rows, state in zip(expected, states, strict=True):
        assert np.array_equal(state, np.array([r[0].reshape(-1) for r in rows]))
        logits = np.array([r[2] for r in rows]) / 65536
        exact = np.log(np.exp(logits).sum(1))[:, None] - logits
        targets = random.integers(0, spec['vocab'], size=(len(rows), 3))
        picked, largest, loss = batched.head(state, targets)
        assert picked.tolist() == [r[1] for r in rows]
        assert largest.tolist() == logits.argmax(1).tolist()
        assert np.allclose(loss, np.take_along_axis(exact, targets, 1), rtol=0, atol=1e-9)
        assert np.array_equal(batched.head(state, targets[:, 0])[2], loss[:, 0])


def test_bounds(lib):
    spec, weights = small_model(0, False)
    model = BatchedReference(spec, weights, lib)
    for wrong in ([spec['vocab']], [-1], [0] * (spec['seq'] + 1)):
        with pytest.raises(ValueError):
            model.forward({0: wrong})
    with pytest.raises(ValueError):
        BatchedReference(dict(spec, residual_projection=False), weights, lib)


def test_split_feed_forward(lib):
    """Two narrower blocks: nearly the same numbers as one, and the batched model equals the decoder."""
    spec, weights = small_model(5, False)
    spec.pop('head_basis', None)
    cut = split_feed_forward(spec, weights, 2)
    assert cut[0]['d_ff'] == 550 and 'model.layers.0.mlp.part1.down_proj.weight' in cut[1]
    whole, parts = ScaledIntegerDecoder(spec, weights), ScaledIntegerDecoder(*cut)
    fast = BatchedReference(*cut, lib)
    fast.start(1, 8)
    tokens = [3, 90, 14, 14, 77]
    states = fast.forward({0: tokens})
    for position, token in enumerate(tokens):
        one, _ = whole.step(token)
        two, _ = parts.step(token)
        assert np.abs(np.asarray(one) - np.asarray(two)).max() < 0.05 * np.abs(np.asarray(one)).max()
        np.testing.assert_array_equal(states[position], np.asarray(parts.trace['model.norm.weight']).reshape(-1))

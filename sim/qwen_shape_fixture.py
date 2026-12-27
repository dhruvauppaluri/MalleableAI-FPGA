"""Separate width and vocabulary stress tests for the scaled product top."""
import argparse
from pathlib import Path

import numpy as np

from sim.scaled_decoder_fixture import byte_cache, make_fixture
from tests.test_fabric_decode import _spec, synthetic_weights


def generate(prefix, large_vocab, corrected=False, pair_queries=True, stream_bytes=32, compact=False,
             packed=False, weight_correction=True, pass_inputs=None, sides=1, batched=False, joined=False, capture=True, spans=False):
    if large_vocab:
        spec = _spec(d_model=4, head_dim=8, n_heads=2, vocab=large_vocab, seq=5)
        prompt = [large_vocab - 1, 1, 2, 3]
    else:
        spec = _spec(d_model=1024, head_dim=128, n_heads=16, n_kv_heads=8,
                     d_ff=3072, vocab=32, seq=5)
        prompt = [1, 7, 11, 3]
    spec.update(weight_correction=weight_correction, pair_queries=pair_queries, residual_projection=corrected, qk_norm=True, rope_layout='half_split')
    if compact:
        spec.update(tie_word_embeddings=True, compact_tied=True)
        prompt = [0, 7, 8, 31]
    weights = synthetic_weights(spec)
    if compact:
        del weights['lm_head.weight']
    if large_vocab:
        # The larger fixture puts equal maxima in different tiles. The
        # last prompt token must feed the earliest winning row back to gather.
        weights['lm_head.weight'] = np.zeros((large_vocab, 4))
        weights['lm_head.weight'][[65536, large_vocab - 2]] = 0.5
        for token in (prompt[0], prompt[-1]):
            weights['model.embed_tokens.weight'][token] = [0.5] * 4
    if packed:
        byte_cache(spec, weights, prompt, 1)
    make_fixture(prefix, spec, weights, prompt, 1, stream_bytes=stream_bytes, seq_engine=True,
                 pass_inputs=pass_inputs, sides=sides, batched=batched, joined=joined, spans=spans, capture_intermediates=capture)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--large-vocab', type=int, nargs='?', const=65539, choices=(65539, 262144))
    parser.add_argument('--corrected', action='store_true')
    parser.add_argument('--single-query', action='store_true')
    parser.add_argument("--stream-bytes", type=int, choices=(32, 64, 128, 1024), default=32)
    parser.add_argument('--compact-tied', action='store_true')
    parser.add_argument('--byte-cache', action='store_true')
    parser.add_argument('--plain-weights', action='store_true', help='no weight correction (ADR-0020)')
    parser.add_argument('--pass-inputs', type=int, choices=(2, 4, 6))
    parser.add_argument('--batched', action='store_true')
    parser.add_argument('--joined', action='store_true', help='one pass for matrices with the same input')
    parser.add_argument('--spans', action='store_true', help='one attend for all heads (ADR-0025)')
    parser.add_argument('--timing', action='store_true', help='check tokens and caches only: the commands of a product step')
    parser.add_argument('--sides', type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    generate(args.prefix, args.large_vocab, args.corrected, not args.single_query, args.stream_bytes, args.compact_tied,
             args.byte_cache, not args.plain_weights, args.pass_inputs, args.sides, args.batched, args.joined, not args.timing, args.spans)

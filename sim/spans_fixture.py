"""One small layer with the head shape of Qwen3-0.6B, for one attend over all heads (ADR-0025)."""
import argparse
from pathlib import Path

from sim.scaled_decoder_fixture import byte_cache, make_fixture
from tests.test_fabric_decode import _spec, synthetic_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--apart', action='store_true', help='one attend a head')
    parser.add_argument('--sides', type=int, default=2)
    args = parser.parse_args()
    prompt = [1, 7, 11, 3]
    spec = _spec(d_model=64, head_dim=128, n_heads=16, n_kv_heads=8, d_ff=32, vocab=32, seq=len(prompt) + args.steps)
    spec.update(weight_correction=False, residual_projection=True, qk_norm=True, rope_layout='half_split')
    weights = synthetic_weights(spec)
    byte_cache(spec, weights, prompt, args.steps)
    make_fixture(args.prefix, spec, weights, prompt, args.steps, stream_bytes=1024, seq_engine=True, pass_inputs=6 if args.sides == 3 else 4,
                 sides=args.sides, batched=True, joined=True, spans=not args.apart, capture_intermediates=False)


if __name__ == '__main__':
    main()

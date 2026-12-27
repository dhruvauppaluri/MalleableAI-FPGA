"""Generate AXI commands and bit-exact scaled decoder checks."""

import argparse
from pathlib import Path

import numpy as np

from compiler.decoder import pack_i8
from compiler.fabric import FabricConfig
from compiler.scaled_decoder import compile_scaled_decoder, stream_tokens, turn_lanes
from compiler.scaled_integer import ScaledIntegerDecoder
from sim.v2_decoder_fixture import write_fixture
from tests.test_fabric_decode import _spec, synthetic_weights


def reference(spec, weights, prompt, decode_steps):
    """Expected observations only: every key names a captured region."""
    return reference_with_state(spec, weights, prompt, decode_steps)[0]


def reference_with_state(spec, weights, prompt, decode_steps):
    """Expected observations plus the per-layer windows and caches that
    apply_rings needs to lay out sliding-window rings."""
    model = ScaledIntegerDecoder(spec, weights)
    expected = {}
    tokens = list(prompt)
    for position in range(len(prompt) + decode_steps):
        logits, _ = model.step(tokens[position])
        prefix = f't{position}.'
        expected.update({prefix + name: value.reshape(-1).tolist()
                         for name, value in model.trace.items()})
        expected.update({prefix + name: (pack_i8(value.tolist()) if name.endswith('.packed_input')
                                         else value.tolist())
                         for name, value in model.projection_trace.items()})
        generated = int(np.argmax(logits))
        expected[prefix + 'token'] = [generated]
        if position + 1 >= len(prompt):
            tokens.append(generated)
    for layer, (keys, values) in enumerate(model.cache):
        # AXI cache layout is head, slot, component (rings are applied later).
        expected[f'cache{layer}.keys'] = np.asarray(keys).transpose(1, 0, 2).reshape(-1).tolist()
        expected[f'cache{layer}.values'] = np.asarray(values).transpose(1, 0, 2).reshape(-1).tolist()
    return expected, model.windows, model.cache


def apply_rings(state, observations, spec, *, batch=4):
    """A sliding-window layer's cache is a ring sized by the compiler: position
    p in slot p % slots, the latest write wins, untouched slots stay zero."""
    expected, windows, cache = state
    kv_width = spec['n_kv_heads'] * spec['head_dim']
    if spec.get('kv_shifts') is not None:
        for layer, entries in enumerate(cache):
            for name, rows in zip(('keys', 'values'), entries):
                region = f'cache{layer}.{name}'
                heads = np.ascontiguousarray(np.asarray(rows, dtype=np.int8).transpose(1, 0, 2))
                words = heads.reshape(-1).view('<u4')
                memory = np.zeros(observations[region][1], dtype=np.uint32)
                memory[:len(words)] = words
                expected[region] = turn_lanes(memory).tolist()
        return expected
    for layer, window in enumerate(windows):
        pages = spec.get('seq_block_order')
        if window is None and pages is None:
            continue
        slots = observations[f'cache{layer}.keys'][1] // kv_width
        ring_size = slots
        if pages is not None and window is not None:
            ring_size = 1 << (window + batch - 2).bit_length()
        for name, entries in zip(('keys', 'values'), cache[layer]):
            entries = np.asarray(entries)
            ring = np.zeros((slots, *entries.shape[1:]), dtype=entries.dtype)
            for position, entry in enumerate(entries):
                logical = position % ring_size
                slot = logical if pages is None else 32 * pages[logical // 32] + logical % 32
                ring[slot] = entry
            expected[f'cache{layer}.{name}'] = ring.transpose(1, 0, 2).reshape(-1).tolist()
    return expected


def make_fixture(prefix, spec, weights, prompt, decode_steps, *, capture_intermediates=True,
                 config=None, step_configs=None, stream_bytes=None, telemetry=False,
                 fuse_scales=True, seq_engine=False, pass_inputs=None, sides=1, turns=None, batched=False, joined=False, spans=False):
    if config is None:
        config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
    program = compile_scaled_decoder(spec, weights, prompt, decode_steps, config,
                                     capture_intermediates=capture_intermediates,
                                     step_configs=step_configs, stream_bytes=stream_bytes,
                                     telemetry=telemetry, fuse_scales=fuse_scales,
                                     seq_engine=seq_engine, pass_inputs=pass_inputs, sides=sides, turns=turns, batched=batched, joined=joined, spans=spans)
    batch = stream_tokens(stream_bytes) if stream_bytes and fuse_scales and step_configs is None else 1
    if turns is None:
        expected = apply_rings(reference_with_state(spec, weights, prompt, decode_steps),
                               program.observations, spec, batch=batch)
    else:                                          # every request gives what it gives alone
        expected = {}
        for r, (tokens, steps) in enumerate(zip(prompt, decode_steps, strict=True)):
            own = {name.partition('.')[2]: region for name, region in program.observations.items()
                   if name.startswith(f'r{r}.')}
            state = apply_rings(reference_with_state(spec, weights, tokens, steps), own, spec, batch=batch)
            expected.update({f'r{r}.{name}': words for name, words in state.items()})
    if stream_bytes and fuse_scales:
        # Fused projections never materialise INT32 accumulators.
        expected = {k: v for k, v in expected.items() if not k.endswith('.accumulator')}
    if capture_intermediates and set(expected) != set(program.observations):
        missing = sorted(set(expected).difference(program.observations))
        unexpected = sorted(set(program.observations).difference(expected))
        raise ValueError(f'reference and lowering disagree on observations: {missing=}, {unexpected=}')
    return write_fixture(prefix, program, expected)


def guessed_turns(spec, weights, prompt, decode_steps):
    """Prompt pairs, then steps with a right guess, a wrong one and none, in turn."""
    model = ScaledIntegerDecoder(spec, weights)
    text = list(prompt)
    for position in range(len(prompt) + decode_steps):
        logits, _ = model.step(text[position])
        if position + 1 >= len(prompt):
            text.append(int(np.argmax(logits)))
    turns = [[(0, min(2, len(prompt) - p))] for p in range(0, len(prompt), 2)]
    position, kind = len(prompt), 0
    while position < len(prompt) + decode_steps:
        if position + 2 > len(prompt) + decode_steps or kind % 3 == 2:
            turns.append([(0, 1)])
        else:
            guess = text[position + 1]
            turns.append([(0, 1, (guess + 1) % spec['vocab'])] if kind % 3 else [(0, 2, guess)])
        position += turns[-1][0][1]
        kind += 1
    return turns


def byte_cache(spec, weights, prompt, decode_steps):
    """Give a synthetic model shifts that fit the keys and values of its own run,
    except a few that clip."""
    model = ScaledIntegerDecoder(spec, weights)
    token = prompt[0]
    for position in range(len(prompt) + decode_steps):
        logits, _ = model.step(token)
        token = prompt[position + 1] if position + 1 < len(prompt) else int(np.argmax(logits))
    peaks = np.array([[np.abs(np.asarray(part)).max(0) for part in layer] for layer in model.cache])
    shifts = np.ceil(np.log2(np.maximum(peaks, 1) / 127)).clip(0, 24).astype(int)
    shifts[..., ::7] = np.maximum(shifts[..., ::7] - 1, 0)
    spec['kv_shifts'] = shifts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--prompt', default='1,7,11', help='comma-separated token IDs')
    parser.add_argument('--decode-steps', type=int, default=1)
    parser.add_argument('--head-dim', type=int, choices=(4, 8, 16, 32, 64, 128, 256), default=8)
    parser.add_argument('--no-intermediates', action='store_true')
    parser.add_argument('--byte-cache', action='store_true', help='8-bit keys and values (ADR-0019)')
    parser.add_argument('--reconfigure', action='store_true')
    parser.add_argument('--stream-bytes', type=int, default=None,
                        help='stream weights from the wide port (STREAM_GEMV) at this beat width')
    parser.add_argument('--telemetry', action='store_true')
    parser.add_argument('--qk-norm', action='store_true', help='Qwen3-style per-head Q/K RMSNorm')
    parser.add_argument('--model-width', type=int)
    parser.add_argument('--half-split', action='store_true')
    parser.add_argument('--kv-heads', type=int, default=1,
                        help='KV heads of the synthetic model (must divide its query heads)')
    parser.add_argument('--window', type=int, default=None,
                        help='sliding window (power of two) for the layers marked sliding')
    parser.add_argument('--layer-types', default=None,
                        help='comma-separated full/sliding per layer (needs --seq-engine)')
    parser.add_argument('--seq-engine', action='store_true',
                        help='KV through the sequence state engine (SEQ_APPEND / SEQ_ATTEND)')
    parser.add_argument('--unfused', action='store_true',
                        help='with --stream-bytes, keep scale DMA and the separate requantise pass')
    parser.add_argument('--pass-inputs', type=int, choices=(2, 4), help='vectors one weight pass serves')
    parser.add_argument('--sides', type=int, choices=(1, 2, 3), default=1, help='position lanes (ADR-0021)')
    parser.add_argument('--batched', action='store_true', help='batched vector commands (ADR-0022)')
    parser.add_argument('--joined', action='store_true', help='one pass for matrices with the same input')
    parser.add_argument('--spans', action='store_true', help='one attend for all heads (ADR-0025)')
    parser.add_argument('--turns', choices=('guesses', 'requests'),
                        help='guess next tokens, or run the prompt and its reverse as two requests')
    parser.add_argument('--corrected', action='store_true', help='residual projections')
    parser.add_argument('--plain-weights', action='store_true', help='no weight correction (ADR-0020)')
    args = parser.parse_args()
    try:
        prompt = tuple(int(token) for token in args.prompt.split(','))
    except ValueError as exc:
        parser.error(str(exc))
    if args.checkpoint:
        from sim.validate_v2_checkpoint import load_checkpoint

        spec, weights = load_checkpoint(args.checkpoint)
    else:
        d_model = max(16, 2 * args.head_dim)
        spec = _spec(n_layers=2, d_model=args.model_width or d_model, rope_layout='half_split' if args.half_split else 'adjacent',
                     n_heads=d_model // args.head_dim, n_kv_heads=args.kv_heads,
                     head_dim=args.head_dim, d_ff=32, vocab=32,
                     seq=max(1, len(prompt) + args.decode_steps))
        if args.qk_norm:
            spec = dict(spec, qk_norm=True)
        weights = synthetic_weights(spec)
    if args.layer_types:
        spec = dict(spec, sliding_window=args.window,
                    layer_types=[{'full': 'full_attention', 'sliding': 'sliding_attention'}[t]
                                 for t in args.layer_types.split(',')])
    spec = dict(spec, residual_projection=args.corrected, weight_correction=not args.plain_weights)
    if args.byte_cache:
        byte_cache(spec, weights, prompt, args.decode_steps)
    step_configs = None
    if args.reconfigure:
        cycle = [FabricConfig(active_columns=columns, active_lanes=lanes, exec_mode='gemv')
                 for columns, lanes in ((8, 16), (4, 8), (2, 16), (8, 8))]
        step_configs = [cycle[position % len(cycle)]
                        for position in range(len(prompt) + args.decode_steps)]
    turns, steps = None, args.decode_steps
    if args.turns == 'guesses':
        turns = guessed_turns(spec, weights, prompt, steps)
        prompt, steps = [prompt], [steps]
    elif args.turns == 'requests':
        turns = [[(0, 1), (1, 1)]] * (len(prompt) + steps)
        prompt, steps = [prompt, prompt[::-1]], [steps, steps]
    make_fixture(args.prefix, spec, weights, prompt, steps,
                 capture_intermediates=not args.no_intermediates, step_configs=step_configs,
                 stream_bytes=args.stream_bytes, telemetry=args.telemetry,
                 fuse_scales=not args.unfused, seq_engine=args.seq_engine, pass_inputs=args.pass_inputs,
                 sides=args.sides, turns=turns, batched=args.batched, joined=args.joined, spans=args.spans)


if __name__ == '__main__':
    main()

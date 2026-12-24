"""Compile and generate independent reference observations for the RTL decoder."""

import argparse
from pathlib import Path

from compiler.decoder import compile_decoder, pack_i8
from compiler.fabric import FabricConfig
from malleable.llm.fabric_execute import FabricEngine, greedy_token
from tests.test_fabric_decode import _spec, synthetic_weights
from verification.integer_ops import (
    apply_rope, logits_i32, matvec_i8, residual, rmsnorm_gains,
    streaming_attention, swiglu_i8,
)


def reference(spec, weights, prompt, steps):
    engine = FabricEngine(spec, weights)
    packed = engine.pack
    head_dim = spec['head_dim']
    cache = [[([], []) for _ in range(spec['n_kv_heads'])] for _ in packed['layers']]
    expected = {}
    generated = 0
    for pos in range(steps):
        prefix = f't{pos}'
        token = prompt[pos] if pos < len(prompt) else generated
        hidden = packed['embed'][token]
        expected[prefix + '.embedding'] = pack_i8(hidden)
        for li, layer in enumerate(packed['layers']):
            name = prefix + f'.L{li}'

            def save(op, value):
                expected[name + '.' + op] = pack_i8(value)
                return value

            def project(op, value):
                weight = layer[op]
                return save(op, matvec_i8(weight['w'], value, weight['multiplier'], weight['shift']))

            n1 = save('n1', rmsnorm_gains(hidden, layer['n1']))
            q, k, v = (project(axis, n1) for axis in ('q', 'k', 'v'))

            def rotate(values):
                return [x for i in range(0, len(values), head_dim)
                        for x in apply_rope(values[i:i + head_dim], pos, spec['rope_theta'])]

            qr, kr = save('qr', rotate(q)), save('kr', rotate(k))
            for i, (keys, values) in enumerate(cache[li]):
                keys.append(kr[head_dim*i:head_dim*(i + 1)])
                values.append(v[head_dim*i:head_dim*(i + 1)])
            context = []
            for i in range(spec['n_heads']):
                keys, values = cache[li][i * spec['n_kv_heads'] // spec['n_heads']]
                context.extend(streaming_attention(qr[head_dim*i:head_dim*(i + 1)], keys, values))
            save('attention', context)
            r1 = save('r1', residual(hidden, project('o', context)))
            n2 = save('n2', rmsnorm_gains(r1, layer['n2']))
            gate, up = project('gate', n2), project('up', n2)
            gated = save('swiglu', [swiglu_i8(g, u) for g, u in zip(gate, up)])
            hidden = save('hidden', residual(r1, project('down', gated)))
        final = rmsnorm_gains(hidden, packed['final_norm'])
        expected[prefix + '.final'] = pack_i8(final)
        logits = logits_i32(packed['lm_head']['w'], final)
        assert logits == engine.step(token)
        generated = greedy_token(logits, spec['vocab'])
        expected[prefix + '.logits'] = logits
        expected[prefix + '.token'] = [generated]
    for li, heads in enumerate(cache):
        for axis, name in enumerate(('keys', 'values')):
            expected[f'cache{li}.{name}'] = [
                word for entry in heads for head in entry[axis] for word in pack_i8(head)
            ]
    return packed, expected


def write_words(path, words, digits):
    with path.open('w', encoding='ascii') as output:
        for start in range(0, len(words), 65536):
            output.write(''.join(f'{word:0{digits}x}\n' for word in words[start:start + 65536]))


def make_fixture(prefix, *, width=16, kv_heads=2, prompt_length=4, decode_steps=4,
                 columns=8, lanes=16, weight_seed=17, weight_policy='stream',
                 measure=False, reconfigure=False, column_schedule=None, head_dim=4):
    if width % head_dim:
        raise ValueError('model width must be divisible by head dimension')
    spec = _spec(n_layers=2, d_model=width, n_heads=width // head_dim, n_kv_heads=kv_heads, head_dim=head_dim,
                 d_ff=2 * width, vocab=32, seq=prompt_length + decode_steps)
    prompt = tuple((2, 7, 11, 3)[i] if i < 4 else (7 * i + 2) % spec['vocab']
                   for i in range(prompt_length))
    packed, expected = reference(spec, synthetic_weights(spec, weight_seed), prompt, spec['seq'])
    cfg = FabricConfig(active_columns=columns, active_lanes=lanes, exec_mode='gemv')
    configs = None
    if column_schedule is not None:
        configs = [FabricConfig(active_columns=count, active_lanes=lanes, exec_mode='gemv')
                   for count in column_schedule]
    elif reconfigure:
        compact = FabricConfig(active_columns=1, active_lanes=4, exec_mode='gemv')
        configs = [cfg if i % 2 == 0 else compact for i in range(spec['seq'])]
    program = compile_decoder(spec, packed, prompt, decode_steps, cfg,
                              capture_intermediates=not measure,
                              weight_policy=weight_policy, step_configs=configs)
    return write_fixture(prefix, program, expected)


def write_fixture(prefix, program, expected):
    checks = []
    for name, (base, size) in program.observations.items():
        values = expected[name]
        assert len(values) == size, name
        checks.extend(((base + i) << 32) | (value & 0xffffffff)
                      for i, value in enumerate(values))
    write_words(prefix.with_suffix('.commands'), program.commands, 32)
    bank_words = 1 << 28  # v2_axi_top_tb.BANK_WORDS
    write_words(prefix.with_suffix('.memory'), program.memory[:bank_words], 8)
    if len(program.memory) > bank_words:
        write_words(prefix.with_suffix('.high'), program.memory[bank_words:], 8)
    write_words(prefix.with_suffix('.checks'), checks, 16)
    write_words(prefix.with_suffix('.sizes'), [
        len(program.commands), len(program.memory), len(checks), program.scratch_words,
    ], 8)
    return program


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--columns', type=int, default=8)
    parser.add_argument('--lanes', type=int, default=16)
    parser.add_argument('--weight-seed', type=int, default=17)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--head-dim', type=int, default=4)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--kv-heads', type=int, default=2)
    parser.add_argument('--prompt-length', type=int, default=4)
    parser.add_argument('--decode-steps', type=int, default=4)
    parser.add_argument('--measure', action='store_true')
    parser.add_argument('--weight-policy', choices=('stream', 'prefetch', 'resident'), default='stream')
    parser.add_argument('--reconfigure', action='store_true')
    args = parser.parse_args()
    if args.checkpoint is not None:
        from sim.validate_v2_checkpoint import load_checkpoint

        spec, weights = load_checkpoint(args.checkpoint)
        # BOS and two fixed in-vocabulary IDs, followed by RTL greedy feedback.
        prompt = (1, 7, 11)
        packed, expected = reference(spec, weights, prompt, len(prompt) + args.decode_steps)
        config = FabricConfig(active_columns=args.columns, active_lanes=args.lanes, exec_mode='gemv')
        program = compile_decoder(spec, packed, prompt, args.decode_steps, config,
                                  capture_intermediates=not args.measure)
        write_fixture(args.prefix, program, expected)
        return
    make_fixture(args.prefix, width=args.width, head_dim=args.head_dim, kv_heads=args.kv_heads,
                 prompt_length=args.prompt_length, decode_steps=args.decode_steps,
                 columns=args.columns, lanes=args.lanes, weight_seed=args.weight_seed,
                 weight_policy=args.weight_policy, measure=args.measure, reconfigure=args.reconfigure)


if __name__ == '__main__':
    main()

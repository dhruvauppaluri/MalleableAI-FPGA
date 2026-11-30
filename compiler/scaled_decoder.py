"""Lower the scaled Q16 decoder to AXI commands and signed INT8 GEMV."""

import numpy as np

from .codegen import COUNTER_NAMES, emit_hardware_v1
from .decoder import DecoderProgram
from .isa import Instr
from .scaled_integer import ScaledIntegerDecoder


def compile_scaled_decoder(spec, weights, prompt, decode_steps, config, *,
                           lanes=16, matrix_columns=8, capture_intermediates=False,
                           step_configs=None, stream_bytes=None, telemetry=False,
                           fuse_scales=True):
    """Compile causal prefill and greedy feedback with external AXI KV storage.

    With ``stream_bytes=None`` per-row weights are DMA-staged through a reusable
    scratch window and multiplied by the column array (GEMV), and the whole
    embedding table is resident in scratch. With ``stream_bytes`` set, weight
    rows are padded to that beat width, streamed from the wide port into
    STREAM_GEMV, and each token's embedding row is fetched with DMA_GATHER, so
    neither weights nor the embedding table occupy scratch. Arithmetic is
    identical in both modes.

    A single KV head history is staged per attention group. The most recent
    key and value are stored before the history is fetched. ``telemetry``
    appends a COUNTER_SNAPSHOT and DMA_STORE after every token; the external
    addresses are returned in ``DecoderProgram.telemetry``.

    With streaming and ``fuse_scales`` (default), each matrix is stored as
    groups of ``stream_bytes // 4`` rows preceded by one beat of Q30 row
    scales, and STREAM_GEMV_Q16 writes restored Q16 outputs directly: no
    scale DMA, no INT32 accumulator buffer and no separate requantise pass.
    Accumulator observations are then unavailable by construction.
    """
    streaming = stream_bytes is not None
    if streaming and (type(stream_bytes) is not int or stream_bytes < 4
                      or stream_bytes & (stream_bytes - 1)):
        raise ValueError('stream width must be a power-of-two byte count')
    packed = ScaledIntegerDecoder(spec, weights)
    d, ff = spec['d_model'], spec['d_ff']
    heads, kv_heads, hd = spec['n_heads'], spec['n_kv_heads'], spec['head_dim']
    vocab, layers = spec['vocab'], spec['n_layers']
    prompt = tuple(prompt)
    if (not prompt or any(type(token) is not int or not 0 <= token < vocab for token in prompt)
            or type(decode_steps) is not int or decode_steps < 0):
        raise ValueError('invalid prompt or decode length')
    steps = len(prompt) + decode_steps
    if steps > min(spec['seq'], 4096):
        raise ValueError('decode exceeds KV capacity')
    if step_configs is not None and len(step_configs) != steps:
        raise ValueError('step configurations must cover the entire sequence')

    kv_width = hd * kv_heads
    shapes = {
        'self_attn.q_proj': (d, d), 'self_attn.k_proj': (kv_width, d),
        'self_attn.v_proj': (kv_width, d), 'self_attn.o_proj': (d, d),
        'mlp.gate_proj': (ff, d), 'mlp.up_proj': (ff, d), 'mlp.down_proj': (d, ff),
    }
    weight_capacity = max(r * ((c + 3) // 4) for r, c in [*shapes.values(), (vocab, d)])
    # Signed INT8 activation quantization uses [-127, 127]. Keeping matrix
    # columns within the descriptor also bounds worst-case accumulation to INT32.
    resident = () if streaming else (vocab * d, weight_capacity)
    if max(*resident, d, ff, vocab, len(prompt)) > 65535:
        raise ValueError('model tensors exceed scaled command capacity')

    schedule = []
    memory = []
    observations = {}
    scratch_size = 0

    def scratch(words):
        nonlocal scratch_size
        base = scratch_size
        scratch_size += words
        if scratch_size > 65536:
            raise ValueError('scaled decoder scratchpad capacity exceeded')
        return base

    def external(words, align=4):
        while (len(memory) * 4) % align:
            memory.append(0)
        address = len(memory) * 4
        memory.extend(int(value) & 0xffffffff for value in words)
        return address

    def emit(opcode, target, **meta):
        schedule.append(Instr(opcode, target, meta))

    def load(target, address, base, words):
        emit('DMA_LOAD', target, address=address, local=base, words=words)

    def store(target, address, base, words):
        emit('DMA_STORE', target, address=address, local=base, words=words)

    def observe(name, base, words, *, required=False):
        if required or capture_intermediates:
            address = external([0] * words)
            store(name, address, base, words)
            observations[name] = (address // 4, words)

    def vector(name, op, source, output, count, **fields):
        emit('VECTOR_OP', name, op=op, source=source, output=output, count=count, **fields)

    def constant(name):
        return external(packed.constants[name].flat)

    fused = streaming and fuse_scales

    def matrix(name, rows, columns):
        byte_weights, row_scales = packed.matrices[name]
        row_bytes = (-(-columns // stream_bytes) * stream_bytes if streaming
                     else 4 * ((columns + 3) // 4))
        padded = np.zeros((rows, row_bytes), dtype=np.uint8)
        padded[:, :columns] = byte_weights
        row_words = padded.reshape(rows, -1, 4).copy().view('<u4').reshape(rows, -1)
        if fused:
            group = stream_bytes // 4
            words = []
            for first in range(0, rows, group):
                scales = [int(x) for x in row_scales[first:first + group]]
                words.extend(scales + [0] * (group - len(scales)))
                words.extend(int(x) for x in row_words[first:first + group].reshape(-1))
            return external(words, align=stream_bytes), None, rows, columns, None
        address = external(row_words.reshape(-1), align=stream_bytes if streaming else 4)
        return address, external(row_scales), rows, columns, rows * row_bytes // 4

    matrices = []
    norms = []
    cache = []
    for layer in range(layers):
        prefix = f'model.layers.{layer}.'
        matrices.append({name: matrix(prefix + name + '.weight', *shape)
                         for name, shape in shapes.items()})
        norms.append([constant(prefix + name + '.weight')
                      for name in ('input_layernorm', 'post_attention_layernorm')])
        cache.append([external([0] * (steps * kv_width)) for _ in range(2)])
    gain_final = constant('model.norm.weight')
    vocabulary = matrix('lm_head.weight', vocab, d)

    table = scratch(4097)
    embedding = None if streaming else scratch(vocab * d)
    tokens = scratch(len(prompt))
    next_token = scratch(1)
    weights_base = None if streaming else scratch(weight_capacity)
    counters = scratch(2 * len(COUNTER_NAMES)) if telemetry else None
    telemetry_addresses = []
    scales = None if fused else scratch(max(d, ff, vocab))
    accumulators = None if fused else scratch(max(d, ff, vocab))
    packed_input = scratch((max(d, ff) + 3) // 4)
    step = scratch(1)
    coefficients = scratch(hd)
    gains = scratch(d)
    epsilon = scratch(1)
    hidden = [scratch(d), scratch(d)]
    norm = scratch(d)
    q, k, v = scratch(d), scratch(kv_width), scratch(kv_width)
    qr, kr = scratch(d), scratch(kv_width)
    history_keys, history_values = scratch(steps * hd), scratch(steps * hd)
    context, projected, residual = scratch(d), scratch(d), scratch(d)
    gate, up, gated = scratch(ff), scratch(ff), scratch(ff)
    logits = scratch(vocab)

    def normalize(name, source, address):
        load(name + '.gain', address, gains, d)
        vector(name, 'scaled_rmsnorm', source, norm, d, auxiliary=gains, extra=epsilon)
        observe(name, norm, d)

    def quantize(name, source, count):
        vector(name, 'scaled_quantize', source, packed_input, count, auxiliary=step)

    def projection(name, descriptor, output):
        address, scale_address, rows, columns, weight_words = descriptor
        observe(name + '.packed_input', packed_input, (columns + 3) // 4)
        observe(name + '.activation_step', step, 1)
        if fused:
            emit('STREAM_GEMV_Q16', name, address=address, activation=packed_input,
                 output=output, rows=rows, columns=columns, step=step, tokens=1)
            observe(name, output, rows, required=output == logits)
            return
        load(name + '.scales', scale_address, scales, rows)
        if streaming:
            emit('STREAM_GEMV', name, address=address, activation=packed_input,
                 output=accumulators, rows=rows, columns=columns, tokens=1)
        else:
            load(name + '.weights', address, weights_base, weight_words)
            emit('GEMV', name, activation=packed_input, weight=weights_base,
                 output=accumulators, rows=rows, columns=columns)
        observe(name + '.accumulator', accumulators, rows)
        vector(name, 'scaled_requantize', accumulators, output, rows,
               auxiliary=scales, extra=step)
        observe(name, output, rows, required=output == logits)

    if not 0 <= packed.epsilon < 2**32:
        raise ValueError('RMS epsilon exceeds command capacity')
    emit('CONFIG_UPDATE', 'decoder', config=config)
    embedding_address = constant('model.embed_tokens.weight')
    if not streaming:
        load('embedding_table', embedding_address, embedding, vocab * d)
    load('tokens', external(prompt), tokens, len(prompt))
    load('exponential', external(packed.exponential), table, 4097)
    load('epsilon', external([packed.epsilon]), epsilon, 1)

    previous_config = config
    for position in range(steps):
        prefix = f't{position}.'
        if step_configs is not None and step_configs[position] != previous_config:
            previous_config = step_configs[position]
            emit('CONFIG_UPDATE', prefix, config=previous_config)
        token = tokens + position if position < len(prompt) else next_token
        if streaming:
            emit('DMA_GATHER', prefix + 'embedding', address=embedding_address,
                 local=hidden[0], words=d, index=token, limit=vocab)
        else:
            vector(prefix + 'embedding', 'embed', embedding, hidden[0], d,
                   auxiliary=token, extra=vocab)
        observe(prefix + 'embedding', hidden[0], d)
        rope_address = external([*packed.cosine[position], *packed.sine[position]])
        load(prefix + 'rope_coefficients', rope_address, coefficients, hd)
        for layer in range(layers):
            name = prefix + f'model.layers.{layer}.'
            descriptors = matrices[layer]
            input_base, output_base = hidden[layer % 2], hidden[(layer + 1) % 2]
            normalize(name + 'input_layernorm.weight', input_base, norms[layer][0])
            quantize(name + 'qkv_input', norm, d)
            for axis, output in [('q', q), ('k', k), ('v', v)]:
                kind = f'self_attn.{axis}_proj'
                projection(name + kind + '.weight', descriptors[kind], output)
            vector(name + 'query_rotary', 'scaled_rope', q, qr, d, auxiliary=coefficients)
            vector(name + 'key_rotary', 'scaled_rope', k, kr, kv_width, auxiliary=coefficients)
            observe(name + 'query_rotary', qr, d)
            observe(name + 'key_rotary', kr, kv_width)

            key_address, value_address = cache[layer]
            group = heads // kv_heads
            for kv_head in range(kv_heads):
                past = (position + 1) * hd
                key_head = key_address + 4 * kv_head * steps * hd
                value_head = value_address + 4 * kv_head * steps * hd
                store(name + 'key', key_head + 4 * position * hd, kr + kv_head * hd, hd)
                store(name + 'value', value_head + 4 * position * hd, v + kv_head * hd, hd)
                load(name + 'key_history', key_head, history_keys, past)
                load(name + 'value_history', value_head, history_values, past)
                for head in range(kv_head * group, (kv_head + 1) * group):
                    emit('ATTENTION', name + 'attention_context', op='scaled_attention',
                         source=qr + head * hd, output=context + head * hd, count=position + 1,
                         auxiliary=history_keys, extra=history_values, table=table)
            observe(name + 'attention_context', context, d)
            quantize(name + 'attention_input', context, d)
            projection(name + 'self_attn.o_proj.weight', descriptors['self_attn.o_proj'], projected)
            vector(name + 'attention_residual', 'scaled_residual', input_base, residual, d,
                   auxiliary=projected)
            observe(name + 'attention_residual', residual, d)
            normalize(name + 'post_attention_layernorm.weight', residual, norms[layer][1])
            quantize(name + 'gate_up_input', norm, d)
            projection(name + 'mlp.gate_proj.weight', descriptors['mlp.gate_proj'], gate)
            projection(name + 'mlp.up_proj.weight', descriptors['mlp.up_proj'], up)
            vector(name + 'swiglu', 'scaled_swiglu', gate, gated, ff, auxiliary=up, extra=table)
            observe(name + 'swiglu', gated, ff)
            quantize(name + 'down_input', gated, ff)
            projection(name + 'mlp.down_proj.weight', descriptors['mlp.down_proj'], projected)
            vector(name + 'output', 'scaled_residual', residual, output_base, d, auxiliary=projected)
            observe(name + 'output', output_base, d)

        normalize(prefix + 'model.norm.weight', hidden[layers % 2], gain_final)
        quantize(prefix + 'logits_input', norm, d)
        projection(prefix + 'lm_head.weight', vocabulary, logits)
        vector(prefix + 'token', 'argmax', logits, next_token, vocab)
        observe(prefix + 'token', next_token, 1, required=True)
        if telemetry:
            emit('COUNTER_SNAPSHOT', prefix + 'counters', local=counters)
            address = external([0] * (2 * len(COUNTER_NAMES)))
            store(prefix + 'counters', address, counters, 2 * len(COUNTER_NAMES))
            telemetry_addresses.append(address // 4)
        emit('SYNC', prefix)

    for layer, (keys, values) in enumerate(cache):
        observations[f'cache{layer}.keys'] = (keys // 4, steps * kv_width)
        observations[f'cache{layer}.values'] = (values // 4, steps * kv_width)
    commands = emit_hardware_v1(schedule, lanes=lanes, matrix_columns=matrix_columns,
                                local_words=scratch_size, head_dim=hd,
                                stream_bytes=stream_bytes or 32)
    return DecoderProgram(commands, tuple(memory), observations, scratch_size,
                          tuple(telemetry_addresses))

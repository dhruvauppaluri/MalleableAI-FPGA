"""Lower the scaled Q16 decoder to AXI commands and signed INT8 GEMV."""

import numpy as np

from .codegen import COUNTER_NAMES, SEQ_FIELDS, SEQ_MODES, emit_hardware_v1
from .decoder import DecoderProgram
from .isa import Instr
from .scaled_integer import ScaledIntegerDecoder, layer_windows


def compile_scaled_decoder(spec, weights, prompt, decode_steps, config, *,
                           lanes=16, matrix_columns=8, capture_intermediates=False,
                           step_configs=None, stream_bytes=None, telemetry=False,
                           fuse_scales=True, prefill_batch=4, seq_engine=False):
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

    Fused streaming also batches up to ``prefill_batch`` prompt positions
    layer-major: one STREAM_GEMV_Q16 weight pass serves the whole batch,
    keys and values of the batch are stored before one history load, and
    each token attends over its own causal prefix. Every prompt position
    still produces its logits and token, so observations are unchanged.
    One SYNC ends each batch; ``DecoderProgram.prefill_syncs`` counts them.

    With ``seq_engine`` the sequence state engine (ADR-0014) owns the KV cache:
    each layer gets SEQ_CFG descriptors for the same external layout, every
    token's keys and values are written by one SEQ_APPEND per layer, and each
    query head attends with SEQ_ATTEND, which streams the KV head's history
    from external memory into the attention unit. No history is staged in
    scratch. Arithmetic and every observation are unchanged.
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
    windows = layer_windows(spec)
    if any(w is not None for w in windows) and not seq_engine:
        raise ValueError('sliding-window layers need the sequence state engine')
    # A sliding layer keeps a power-of-two ring; a full layer one slot per step.
    # A batched prefill appends the whole batch before the first of its
    # positions attends, so the ring also holds the batch's newer positions.
    ring_batch = prefill_batch if streaming and fuse_scales and step_configs is None else 1
    slots = [steps if w is None else 1 << (w + ring_batch - 2).bit_length() for w in windows]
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
        if spec.get('qk_norm'):
            norms[-1].append(external([*packed.constants[prefix + 'self_attn.q_norm.weight'].flat,
                                       *packed.constants[prefix + 'self_attn.k_norm.weight'].flat]))
        cache.append([external([0] * (slots[layer] * kv_width)) for _ in range(2)])
    gain_final = constant('model.norm.weight')
    vocabulary = matrix('lm_head.weight', vocab, d)

    # Prompt positions are processed in batches that share each weight pass
    # (fused streaming only; per-position reconfiguration keeps batch 1).
    batch = prefill_batch if fused and step_configs is None else 1
    if type(batch) is not int or not 1 <= batch <= 4:
        raise ValueError('prefill batch must be 1 to 4 tokens')

    def per_token(words):
        return [scratch(words) for _ in range(batch)]

    table = scratch(4097)
    embedding = None if streaming else scratch(vocab * d)
    tokens = scratch(len(prompt))
    next_token = scratch(1)
    token_out = scratch(batch)
    weights_base = None if streaming else scratch(weight_capacity)
    counters = scratch(2 * len(COUNTER_NAMES)) if telemetry else None
    telemetry_addresses = []
    scales = None if fused else scratch(max(d, ff, vocab))
    accumulators = None if fused else scratch(max(d, ff, vocab))
    packed_input = scratch(batch * ((max(d, ff) + 3) // 4))
    step = scratch(batch)
    coefficients = per_token(hd)
    gains = scratch(d)
    epsilon = scratch(1)
    hidden = [per_token(d), per_token(d)]
    norm = per_token(d)
    q, k, v = scratch(batch * d), scratch(batch * kv_width), scratch(batch * kv_width)
    qr, kr = per_token(d), per_token(kv_width)
    qk_norm = bool(spec.get('qk_norm'))
    if qk_norm:
        qn, kn = per_token(d), per_token(kv_width)
        head_gains = scratch(2 * hd)
    if not seq_engine:
        history_keys, history_values = scratch(steps * hd), scratch(steps * hd)
    context, residual = per_token(d), per_token(d)
    projected = scratch(batch * d)
    gate, up = scratch(batch * ff), scratch(batch * ff)
    gated = per_token(ff)
    logits = scratch(batch * vocab)

    def normalize(names, sources, address, count):
        load(names[0] + '.gain', address, gains, d)
        for b in range(count):
            vector(names[b], 'scaled_rmsnorm', sources[b], norm[b], d, auxiliary=gains, extra=epsilon)
            observe(names[b], norm[b], d)

    def quantize(names, sources, count, width):
        stride = (width + 3) // 4
        for b in range(count):
            vector(names[b], 'scaled_quantize', sources[b], packed_input + b * stride, width,
                   auxiliary=step + b)

    def projection(names, descriptor, output, count):
        address, scale_address, rows, columns, weight_words = descriptor
        stride = (columns + 3) // 4
        for b in range(count):
            observe(names[b] + '.packed_input', packed_input + b * stride, stride)
            observe(names[b] + '.activation_step', step + b, 1)
        if fused:
            emit('STREAM_GEMV_Q16', names[0], address=address, activation=packed_input,
                 output=output, rows=rows, columns=columns, step=step, tokens=count)
            for b in range(count):
                observe(names[b], output + b * rows, rows, required=output == logits)
            return
        if count != 1:
            raise AssertionError('only fused streaming batches projections')
        name = names[0]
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
    if seq_engine:
        if layers > 256 or kv_heads > 255 or hd > 255:
            raise ValueError('model exceeds sequence descriptor fields')
        for layer, (key_address, value_address) in enumerate(cache):
            window = windows[layer]
            mode = SEQ_MODES['full'] if window is None else SEQ_MODES['window']
            log2_ring = 0 if window is None else slots[layer].bit_length() - 1
            for field, value in (('key_base', key_address), ('value_base', value_address),
                                 ('head_stride', 4 * slots[layer] * hd),
                                 ('geometry', kv_heads | (hd << 8) | (mode << 16) | (log2_ring << 24)),
                                 ('capacity', slots[layer] if window is None else window)):
                emit('SEQ_CFG', f'layer{layer}.{field}', layer=layer,
                     field=SEQ_FIELDS[field], value=value)

    groups = [list(range(first, min(first + batch, len(prompt))))
              for first in range(0, len(prompt), batch)]
    groups += [[position] for position in range(len(prompt), steps)]
    previous_config = config
    prefill_syncs = 0
    for positions in groups:
        count = len(positions)
        prefixes = [f't{position}.' for position in positions]
        if step_configs is not None and step_configs[positions[0]] != previous_config:
            previous_config = step_configs[positions[0]]
            emit('CONFIG_UPDATE', prefixes[0], config=previous_config)
        for b, position in enumerate(positions):
            token = tokens + position if position < len(prompt) else next_token
            if streaming:
                emit('DMA_GATHER', prefixes[b] + 'embedding', address=embedding_address,
                     local=hidden[0][b], words=d, index=token, limit=vocab)
            else:
                vector(prefixes[b] + 'embedding', 'embed', embedding, hidden[0][b], d,
                       auxiliary=token, extra=vocab)
            observe(prefixes[b] + 'embedding', hidden[0][b], d)
            rope_address = external([*packed.cosine[position], *packed.sine[position]])
            load(prefixes[b] + 'rope_coefficients', rope_address, coefficients[b], hd)
        for layer in range(layers):
            names = [prefix + f'model.layers.{layer}.' for prefix in prefixes]
            descriptors = matrices[layer]
            inputs, outputs = hidden[layer % 2], hidden[(layer + 1) % 2]
            normalize([n + 'input_layernorm.weight' for n in names], inputs, norms[layer][0], count)
            quantize([n + 'qkv_input' for n in names], norm, count, d)
            for axis, output in [('q', q), ('k', k), ('v', v)]:
                kind = f'self_attn.{axis}_proj'
                projection([n + kind + '.weight' for n in names], descriptors[kind], output, count)
            q_in, k_in = [q + b * d for b in range(count)], [k + b * kv_width for b in range(count)]
            if qk_norm:
                # One scaled RMSNorm per head, with the layer's shared q / k gain.
                load(names[0] + 'qk_norm.gains', norms[layer][2], head_gains, 2 * hd)
                for b in range(count):
                    for h in range(heads):
                        vector(names[b] + f'query_norm.{h}', 'scaled_rmsnorm', q_in[b] + h * hd,
                               qn[b] + h * hd, hd, auxiliary=head_gains, extra=epsilon)
                    for h in range(kv_heads):
                        vector(names[b] + f'key_norm.{h}', 'scaled_rmsnorm', k_in[b] + h * hd,
                               kn[b] + h * hd, hd, auxiliary=head_gains + hd, extra=epsilon)
                    observe(names[b] + 'query_norm', qn[b], d)
                    observe(names[b] + 'key_norm', kn[b], kv_width)
                q_in, k_in = qn, kn
            for b in range(count):
                vector(names[b] + 'query_rotary', 'scaled_rope', q_in[b], qr[b], d,
                       auxiliary=coefficients[b])
                vector(names[b] + 'key_rotary', 'scaled_rope', k_in[b], kr[b], kv_width,
                       auxiliary=coefficients[b])
                observe(names[b] + 'query_rotary', qr[b], d)
                observe(names[b] + 'key_rotary', kr[b], kv_width)

            key_address, value_address = cache[layer]
            group = heads // kv_heads
            if seq_engine:
                for b, position in enumerate(positions):
                    emit('SEQ_APPEND', names[b] + 'kv', layer=layer, position=position,
                         key=kr[b], value=v + b * kv_width, words=kv_width)
                for b, position in enumerate(positions):
                    for kv_head in range(kv_heads):
                        for head in range(kv_head * group, (kv_head + 1) * group):
                            emit('SEQ_ATTEND', names[b] + 'attention_context', layer=layer,
                                 head=kv_head, query=qr[b] + head * hd,
                                 output=context[b] + head * hd, table=table,
                                 positions=position + 1)
            for kv_head in range(kv_heads if not seq_engine else 0):
                key_head = key_address + 4 * kv_head * steps * hd
                value_head = value_address + 4 * kv_head * steps * hd
                for b, position in enumerate(positions):
                    store(names[b] + 'key', key_head + 4 * position * hd, kr[b] + kv_head * hd, hd)
                    store(names[b] + 'value', value_head + 4 * position * hd,
                          v + b * kv_width + kv_head * hd, hd)
                # One history load serves every token of the batch (causal prefixes).
                past = (positions[-1] + 1) * hd
                load(names[-1] + 'key_history', key_head, history_keys, past)
                load(names[-1] + 'value_history', value_head, history_values, past)
                for b, position in enumerate(positions):
                    for head in range(kv_head * group, (kv_head + 1) * group):
                        emit('ATTENTION', names[b] + 'attention_context', op='scaled_attention',
                             source=qr[b] + head * hd, output=context[b] + head * hd,
                             count=position + 1, auxiliary=history_keys, extra=history_values,
                             table=table)
            for b in range(count):
                observe(names[b] + 'attention_context', context[b], d)
            quantize([n + 'attention_input' for n in names], context, count, d)
            projection([n + 'self_attn.o_proj.weight' for n in names],
                       descriptors['self_attn.o_proj'], projected, count)
            for b in range(count):
                vector(names[b] + 'attention_residual', 'scaled_residual', inputs[b], residual[b], d,
                       auxiliary=projected + b * d)
                observe(names[b] + 'attention_residual', residual[b], d)
            normalize([n + 'post_attention_layernorm.weight' for n in names], residual,
                      norms[layer][1], count)
            quantize([n + 'gate_up_input' for n in names], norm, count, d)
            projection([n + 'mlp.gate_proj.weight' for n in names], descriptors['mlp.gate_proj'],
                       gate, count)
            projection([n + 'mlp.up_proj.weight' for n in names], descriptors['mlp.up_proj'],
                       up, count)
            for b in range(count):
                vector(names[b] + 'swiglu', 'scaled_swiglu', gate + b * ff, gated[b], ff,
                       auxiliary=up + b * ff, extra=table)
                observe(names[b] + 'swiglu', gated[b], ff)
            quantize([n + 'down_input' for n in names], gated, count, ff)
            projection([n + 'mlp.down_proj.weight' for n in names], descriptors['mlp.down_proj'],
                       projected, count)
            for b in range(count):
                vector(names[b] + 'output', 'scaled_residual', residual[b], outputs[b], d,
                       auxiliary=projected + b * d)
                observe(names[b] + 'output', outputs[b], d)

        normalize([p + 'model.norm.weight' for p in prefixes], hidden[layers % 2], gain_final, count)
        quantize([p + 'logits_input' for p in prefixes], norm, count, d)
        projection([p + 'lm_head.weight' for p in prefixes], vocabulary, logits, count)
        for b in range(count):
            destination = next_token if b == count - 1 else token_out + b
            vector(prefixes[b] + 'token', 'argmax', logits + b * vocab, destination, vocab)
            observe(prefixes[b] + 'token', destination, 1, required=True)
        if telemetry:
            emit('COUNTER_SNAPSHOT', prefixes[-1] + 'counters', local=counters)
            address = external([0] * (2 * len(COUNTER_NAMES)))
            store(prefixes[-1] + 'counters', address, counters, 2 * len(COUNTER_NAMES))
            telemetry_addresses.append(address // 4)
        if positions[-1] < len(prompt):
            prefill_syncs += 1
        emit('SYNC', prefixes[-1])

    for layer, (keys, values) in enumerate(cache):
        observations[f'cache{layer}.keys'] = (keys // 4, slots[layer] * kv_width)
        observations[f'cache{layer}.values'] = (values // 4, slots[layer] * kv_width)
    commands = emit_hardware_v1(schedule, lanes=lanes, matrix_columns=matrix_columns,
                                local_words=scratch_size, head_dim=hd,
                                stream_bytes=stream_bytes or 32)
    return DecoderProgram(commands, tuple(memory), observations, scratch_size,
                          tuple(telemetry_addresses), prefill_syncs)

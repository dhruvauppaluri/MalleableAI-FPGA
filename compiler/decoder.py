"""Lower a batch-one, packed INT8 GQA decoder to the AXI command target."""

from dataclasses import dataclass
import math

import numpy as np

from .codegen import emit_hardware_v1
from .frontend import from_transformer_spec
from .isa import Instr


@dataclass(frozen=True)
class DecoderProgram:
    commands: tuple
    memory: tuple | memoryview
    observations: dict
    scratch_words: int
    telemetry: tuple = ()
    prefill_syncs: int = 0
    live: 'LiveSteps | TripleSteps | ResidentSteps | None' = None


@dataclass(frozen=True)
class LiveSteps:
    """Decode steps to choose from while the program runs (ADR-0023)."""
    starts: tuple                                  # commands after a wrong guess, after a right one
    steps: dict                                    # commands by the position they start at
    outcome: int                                   # word address of: token, next guess, and those of a right guess
    words: tuple                                   # the token of every entry a guess can name
    paired: bool                                   # the prompt ended in a batch of two
    records: int                                   # word address of the embedding records of all tokens
    record_words: int
    spare: int                                     # word address of the record a guess of len(words) names


@dataclass(frozen=True)
class TripleSteps:
    """Decode steps of three positions to choose from while the program runs (ADR-0027).

    `outcome` holds the token of every lane, then (guess, second choice, lead) of every lane, then
    (guess after the guess, unused, unused) of every lane.
    """
    starts: dict                                   # commands by (lane to go on from, source of lane B, source of lane C)
    steps: dict                                    # commands by (position, 'chain' or 'fork', fill the slot before)
    outcome: int
    words: tuple
    lead: int                                      # look ahead when the guess leads the second choice by this much
    records: int
    record_words: int
    spare: int                                     # two records, which guesses 'copy' and 'copy2' name
    lists: tuple = ()                              # byte addresses of both word matrices, before spread_ports


def position_template(positions, parts):
    """(slots, change a position) of commands that differ only in fields linear in the position, from the same
    commands at three positions. The tags, which only name a command in an error, are those of the first."""
    def slots(commands):
        return np.array([(c & 2**64 - 1 & ~0xff00, c >> 64, 0, 0) for c in commands], dtype='<u8')
    first, second, last = map(slots, parts)
    if positions[1] != positions[0] + 1 or not first.shape == second.shape == last.shape:
        raise AssertionError('the parts do not have the same commands')
    change = second - first                        # modulo 2**64, as every sum below
    slot = first - change * np.uint64(positions[0])
    if not np.array_equal(slot + change * np.uint64(positions[2]), last):
        raise AssertionError('a command does not change evenly with the position')
    slot[:, 0] += np.array([c & 0xff00 for c in parts[0]], dtype='<u8')
    return slot, change


@dataclass(frozen=True)
class ResidentSteps:
    """The parts of a program that stays on the card and serves any request (ADR-0028). Fields shared with TripleSteps mean the same.

    `templates` holds, as (slots, change a position), the prompt parts 'three' and 'one' (positions that pick no token)
    'last' (one position, its token and the first guesses) and 'plain' (the position after it, without guessing), and every step by ('chain' or 'fork', fill the slot before).
    """
    starts: dict
    templates: dict
    outcome: int
    words: tuple
    lead: int
    records: int
    record_words: int
    spare: int
    lists: tuple
    tokens: int                                    # word address of a request's tokens, one a position
    capacity: int                                  # positions of the cache
    vocab: int

    def part(self, name, position):
        """The encoded commands of a part that starts at `position`."""
        slot, change = self.templates[name]
        return (slot + change * np.uint64(position)).tobytes()

    def prompt(self, first, stop):
        """The parts that read positions `first` to `stop` - 1: threes, single ones, and the last. Returns (parts, SYNCs)."""
        if not 0 <= first < stop <= self.capacity:
            raise ValueError('the prompt does not fit')
        threes = first + (stop - 1 - first) // 3 * 3
        parts = [self.part('three', p) for p in range(first, threes, 3)]
        parts += [self.part('one', p) for p in range(threes, stop - 1)] + [self.part('last', stop - 1)]
        return parts, len(parts)

    def reads(self, first, stop):
        """The parts that read positions `first` to `stop` - 1 and pick no token, a SYNC each."""
        return self.prompt(first, stop + 1)[0][:-1]


def rope_coefficients(position, theta, head_dim=4):
    """Pack adjacent Q15 coefficient pairs for one attention head."""
    words = []
    for pair in range(head_dim // 2):
        angle = position * (1.0 / theta ** (2 * pair / head_dim))
        cosine = round(math.cos(angle) * 32767)
        sine = round(math.sin(angle) * 32767)
        words.append((cosine & 0xffff) | ((sine & 0xffff) << 16))
    return words


def pack_i8(values):
    values = list(values)
    return [sum((value & 0xff) << (8 * lane) for lane, value in enumerate(values[i:i + 4]))
            for i in range(0, len(values), 4)]


def compile_decoder(spec, packed, prompt, decode_steps, config, *,
                    lanes=16, matrix_columns=8, capture_intermediates=False,
                    weight_policy='stream', step_configs=None):
    """Compile a prompt and autoregressive decode into one command stream.

    The prompt and packed parameters reside in AXI memory. The selected ID
    stays in scratch and becomes the embedding index for each decode step.
    Four-byte aligned INT8 tensors use the same numeric contract as FabricEngine.
    """
    if weight_policy not in ('stream', 'prefetch', 'resident'):
        raise ValueError('unsupported decoder weight policy')
    graph = from_transformer_spec(spec)
    d, ff = spec['d_model'], spec['d_ff']
    heads, kv_heads = spec['n_heads'], spec['n_kv_heads']
    head_dim = spec['head_dim']
    vocab = spec['vocab']
    layers = packed['layers']
    prompt = tuple(prompt)
    if (spec['batch'] != 1 or head_dim not in (4, 8) or heads * head_dim != d or ff % 4
            or spec.get('partial_rotary_factor', 1) != 1):
        raise ValueError('hardware decoder requires batch one and aligned four- or eight-element heads')
    if len(layers) != spec['n_layers'] or any(layer.get('q_norm') is not None or
                                             layer.get('k_norm') is not None for layer in layers):
        raise ValueError('hardware decoder does not support Q/K normalization')
    if (not prompt or any(type(token) is not int or not 0 <= token < vocab for token in prompt)
            or type(decode_steps) is not int or decode_steps < 0):
        raise ValueError('invalid prompt or decode length')
    steps = len(prompt) + decode_steps
    if step_configs is not None and len(step_configs) != steps:
        raise ValueError('step configurations must cover the entire sequence')
    if steps > min(spec['seq'], 4096):
        raise ValueError('decode exceeds KV capacity')

    schedule = []
    memory = []
    observations = {}
    scratch_size = 0

    def scratch(words):
        nonlocal scratch_size
        base = scratch_size
        scratch_size += words
        return base

    def external(words):
        address = len(memory) * 4
        memory.extend(value & 0xffffffff for value in words)
        return address

    def emit(opcode, target, **meta):
        schedule.append(Instr(opcode, target, meta))

    def load(target, address, base, words):
        emit('DMA_LOAD', target, address=address, local=base, words=words)

    def observe(name, base, words, *, required=False):
        if required or capture_intermediates:
            address = external([0] * words)
            emit('DMA_STORE', name, address=address, local=base, words=words)
            observations[name] = (address // 4, words)

    def matrix_address(weight, rows, columns):
        matrix = weight['w']
        if (len(matrix) != rows or any(len(row) != columns for row in matrix)):
            raise ValueError('packed matrix shape does not match decoder')
        if any(not -128 <= value <= 127 for row in matrix for value in row):
            raise ValueError('matrix value is outside signed INT8')
        return external(word for row in matrix for word in pack_i8(row))

    def gain_address(gain, count):
        if len(gain) != count or any(not 1 <= value <= 32767 for value in gain):
            raise ValueError('invalid packed Q8 gain vector')
        return external(gain[i] | (gain[i + 1] << 16) for i in range(0, count, 2))

    dw, fw, hw = d // 4, ff // 4, head_dim // 4
    kv_words = kv_heads * hw
    max_matrix = max(vocab * dw, ff * dw, d * fw, d * dw)
    weights_base = scratch(max_matrix) if weight_policy != 'resident' else None
    alternate_weights = scratch(max_matrix) if weight_policy == 'prefetch' else None
    sums = scratch(max(d, ff, vocab))
    coefficients = scratch(2 * hw)
    gains = scratch(2 * dw)
    token_slots = scratch(len(prompt))
    next_token = scratch(1)
    embedding = scratch(vocab * dw)
    hidden = [scratch(dw), scratch(dw)]
    norm = scratch(dw)
    q, k, v = scratch(dw), scratch(kv_words), scratch(kv_words)
    qr, kr = scratch(dw), scratch(kv_words)
    context = scratch(dw)
    projected = scratch(dw)
    residual = scratch(dw)
    gate, up, gated = scratch(fw), scratch(fw), scratch(fw)
    cache = [(scratch(kv_words * steps), scratch(kv_words * steps)) for _ in layers]

    matrices = []
    for layer in layers:
        shapes = {'q': (d, d), 'k': (kv_heads * head_dim, d), 'v': (kv_heads * head_dim, d),
                  'o': (d, d), 'gate': (ff, d), 'up': (ff, d), 'down': (d, ff)}
        matrices.append({name: (matrix_address(layer[name], *shape), *shape, layer[name])
                         for name, shape in shapes.items()})
    norm_addresses = [(gain_address(layer['n1'], d), gain_address(layer['n2'], d))
                      for layer in layers]
    final_gain = gain_address(packed['final_norm'], d)
    vocabulary = matrix_address(packed['lm_head'], vocab, d)
    embedding_address = matrix_address({'w': packed['embed']}, vocab, d)
    resident = {}
    if weight_policy == 'resident':
        for address, rows, columns, _ in (
                *[entry for matrix in matrices for entry in matrix.values()],
                (vocabulary, vocab, d, None)):
            word_count = rows * (columns // 4)
            base = scratch(word_count)
            resident[address] = base
            load('resident_weights', address, base, word_count)
    rope_addresses = [external(rope_coefficients(position, float(spec.get('rope_theta') or 1e6), head_dim))
                      for position in range(steps)]

    def vector(name, op, source, output, count, **fields):
        emit('VECTOR_OP', name, op=op, source=source, output=output, count=count, **fields)

    def normalize(name, source, output, address):
        load(name + '.gain', address, gains, 2 * dw)
        vector(name, 'rmsnorm', source, output, dw, auxiliary=gains)
        observe(name, output, dw)

    def projection(name, descriptor, activation, output, *, base=None, staged=False):
        address, rows, columns, weight = descriptor
        if base is None:
            base = resident[address] if resident else weights_base
        if not resident and not staged:
            load(name + '.weights', address, base, rows * (columns // 4))
        emit('GEMV', name, activation=activation, weight=base, output=sums,
             rows=rows, columns=columns)
        vector(name, 'requantize', sums, output, rows, multiplier=weight['multiplier'],
               shift=weight['shift'])
        observe(name, output, rows // 4)

    def stage(name, descriptor, base, *, prefetch=False):
        address, rows, columns, _ = descriptor
        emit('PREFETCH' if prefetch else 'DMA_LOAD', name, address=address,
             local=base, words=rows * (columns // 4))

    previous_config = config
    emit('CONFIG_UPDATE', 'decoder', config=config)
    load('prompt', external(prompt), token_slots, len(prompt))
    load('embedding', embedding_address, embedding, vocab * dw)
    layer_prefixes = [node.name.removesuffix('_qkv') for node in graph.nodes if node.op == 'qkv']
    head = next(node for node in graph.nodes if node.op == 'lm_head')
    for position in range(steps):
        prefix = f't{position}'
        if step_configs is not None and step_configs[position] != previous_config:
            previous_config = step_configs[position]
            emit('CONFIG_UPDATE', prefix, config=previous_config)
        token = token_slots + position if position < len(prompt) else next_token
        vector(prefix + '.embedding', 'embed', embedding, hidden[0], dw,
               auxiliary=token, extra=vocab)
        observe(prefix + '.embedding', hidden[0], dw)
        load(prefix + '.rope_coefficients', rope_addresses[position], coefficients, 2 * hw)
        for i, (layer_name, matrix) in enumerate(zip(layer_prefixes, matrices)):
            name = prefix + '.' + layer_name
            source, result = hidden[i % 2], hidden[(i + 1) % 2]
            normalize(name + '.n1', source, norm, norm_addresses[i][0])
            if weight_policy == 'prefetch':
                stage(name + '.q.weights', matrix['q'], weights_base)
                stage(name + '.k.weights', matrix['k'], alternate_weights, prefetch=True)
                projection(name + '.q', matrix['q'], norm, q, staged=True)
                stage(name + '.v.weights', matrix['v'], weights_base, prefetch=True)
                projection(name + '.k', matrix['k'], norm, k, base=alternate_weights, staged=True)
                projection(name + '.v', matrix['v'], norm, v, staged=True)
            else:
                for axis, dest in [('q', q), ('k', k), ('v', v)]:
                    projection(name + '.' + axis, matrix[axis], norm, dest)
            vector(name + '.qr', 'rope', q, qr, dw, auxiliary=coefficients)
            vector(name + '.kr', 'rope', k, kr, kv_words, auxiliary=coefficients)
            observe(name + '.qr', qr, dw)
            observe(name + '.kr', kr, kv_words)
            cache_k, cache_v = cache[i]
            for kv in range(kv_heads):
                emit('CACHE_WRITE', name + '.key', source=kr + kv * hw,
                     output=cache_k + (kv * steps + position) * hw, count=hw)
                emit('CACHE_WRITE', name + '.value', source=v + kv * hw,
                     output=cache_v + (kv * steps + position) * hw, count=hw)
            for hi in range(heads):
                kv = hi * kv_heads // heads
                emit('ATTENTION', name + '.attention', source=qr + hi * hw, output=context + hi * hw,
                     auxiliary=cache_k + kv * steps * hw, extra=cache_v + kv * steps * hw, count=position + 1)
            observe(name + '.attention', context, dw)
            projection(name + '.o', matrix['o'], context, projected)
            vector(name + '.r1', 'residual', source, residual, dw, auxiliary=projected)
            observe(name + '.r1', residual, dw)
            normalize(name + '.n2', residual, norm, norm_addresses[i][1])
            if weight_policy == 'prefetch':
                stage(name + '.gate.weights', matrix['gate'], weights_base)
                stage(name + '.up.weights', matrix['up'], alternate_weights, prefetch=True)
                projection(name + '.gate', matrix['gate'], norm, gate, staged=True)
                projection(name + '.up', matrix['up'], norm, up, base=alternate_weights, staged=True)
            else:
                projection(name + '.gate', matrix['gate'], norm, gate)
                projection(name + '.up', matrix['up'], norm, up)
            vector(name + '.swiglu', 'swiglu', gate, gated, fw, auxiliary=up)
            observe(name + '.swiglu', gated, fw)
            projection(name + '.down', matrix['down'], gated, projected)
            vector(name + '.hidden', 'residual', residual, result, dw, auxiliary=projected)
            observe(name + '.hidden', result, dw)
        # Earlier prompt tokens only populate the causal cache. The final
        # norm and vocabulary head matter once the final prompt token retires.
        if position + 1 < len(prompt) and not capture_intermediates:
            emit('SYNC', prefix)
            continue
        normalize(prefix + '.final', hidden[len(layers) % 2], norm, final_gain)
        if not resident:
            load(head.name, vocabulary, weights_base, vocab * dw)
        emit('GEMV', head.name, activation=norm,
             weight=resident[vocabulary] if resident else weights_base, output=sums,
             rows=vocab, columns=d)
        vector(prefix + '.token', 'argmax', sums, next_token, vocab)
        observe(prefix + '.logits', sums, vocab, required=True)
        observe(prefix + '.token', next_token, 1, required=True)
        emit('SYNC', prefix)
    for i, (keys, values) in enumerate(cache):
        observe(f'cache{i}.keys', keys, kv_words * steps)
        observe(f'cache{i}.values', values, kv_words * steps)
    commands = emit_hardware_v1(schedule, lanes=lanes, matrix_columns=matrix_columns,
                                local_words=scratch_size, head_dim=head_dim)
    return DecoderProgram(commands, tuple(memory), observations, scratch_size)

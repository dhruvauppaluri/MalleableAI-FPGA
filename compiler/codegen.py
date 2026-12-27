from .fabric import UNIFIED_FABRIC, kind7_word, legal_config
from .isa import Instr


def emit(schedule, config):
    if not legal_config(config):
        raise ValueError('refusing to emit an illegal configuration')
    words = []
    try:
        words.append(('kind7', kind7_word(config)))
    except ValueError:
        words.append(('profile-only', {
            'columns': config.active_columns, 'lanes': config.active_lanes,
            'tile_log2': config.tile_log2, 'mode': config.exec_mode,
        }))
    return {'config': words, 'program': [{'op': i.op, 'target': i.target, **i.meta} for i in schedule]}


HARDWARE_VERSION = 1
_HARDWARE_OPCODES = {
    'CONFIG_UPDATE': 1, 'DMA_LOAD': 2, 'GEMV': 3, 'DMA_STORE': 4, 'SYNC': 5,
    'PREFETCH': 6, 'VECTOR_OP': 7, 'ATTENTION': 8, 'CACHE_WRITE': 9, 'CACHE_READ': 10, 'GEMM': 11,
    'STREAM_GEMV': 12, 'DMA_GATHER': 13, 'COUNTER_SNAPSHOT': 14, 'STREAM_GEMV_Q16': 15,
    'SEQ_CFG': 16, 'SEQ_ATTEND': 17, 'SEQ_APPEND': 18, 'HEAD_GATHER': 19,
    'SEQ_READ': 20, 'SEQ_WRITE': 21, 'SEQ_COMMIT': 22, 'SEQ_ROLLBACK': 23, 'SEQ_PREFETCH': 24,
    'SEQ_SEED': 25, 'SEQ_OPEN': 26, 'SEQ_CLOSE': 27, 'SEQ_COPY': 28, 'SEQ_SPILL': 29, 'SEQ_RESTORE': 30, 'LANE_MODE': 31,
}
# LANE_MODE (ADR-0021, ADR-0027): which scratch sides the following commands use.
LANE_MODES = {'both': 0, 'a': 1, 'b': 2, 'twin': 3, 'c': 4, 'chain': 5, 'fork': 6}
MODE_SIDES = {'twin': 2, 'chain': 3, 'fork': 3}     # sides that work in step
# SEQ_CFG fields (ADR-0014). Geometry: [7:0] KV heads, {[18], [15:8]} head dim,
# [17:16] mode (0 FULL, 1 WINDOW), [23:20] format (0 Q16), [28:24] log2 window.
SEQ_FIELDS = {'key_base': 0, 'value_base': 1, 'head_stride': 2, 'geometry': 3, 'capacity': 4}
SEQ_MODES = {'full': 0, 'window': 1, 'state': 2}
# Telemetry words written by COUNTER_SNAPSHOT: low/high pairs, see docs/v2/TELEMETRY.md.
COUNTER_NAMES = (
    'cycles', 'busy_cycles', 'completed_commands', 'narrow_read_beats', 'narrow_write_beats',
    'stream_read_beats', 'stream_starved_cycles', 'matrix_cycles', 'vector_cycles',
    'dma_wait_cycles', 'host_wait_cycles', 'config_commands',
    'seq_read_beats', 'seq_write_beats', 'seq_starved_cycles',
)
STREAM_MAX_COLUMNS = 4096


def lane_counter_names(lanes):
    if type(lanes) is not int or lanes not in (1, 2, 4, 8, 16, 32):
        raise ValueError('invalid HBM lane count')
    return tuple(f'lane_busy_cycles[{i}]' for i in range(lanes)) + (
        'lane_critical_wait_cycles', 'last_config_word')


def seq_geometry(kv_heads, head_dim, mode, ring_log2):
    """Keep bits 17:16 for the mode and put the high dimension bit at 18."""
    if not (1 <= kv_heads <= 255 and 1 <= head_dim <= 256
            and mode in SEQ_MODES.values() and 0 <= ring_log2 <= 31):
        raise ValueError('invalid sequence geometry')
    return (kv_heads | ((head_dim & 255) << 8) | (mode << 16)
            | ((head_dim >> 8) << 18) | (ring_log2 << 24))


def emit_hardware_v1(schedule, *, lanes=4, matrix_columns=1, local_words=256, head_dim=4,
                     stream_bytes=32, stream_tokens=4):
    """Encode an explicit, in-order AXI/GEMV schedule into 128-bit words."""
    if type(head_dim) is not int or head_dim not in (4, 8, 16, 32, 64, 128, 256):
        raise ValueError('unsupported hardware attention head dimension')
    if type(lanes) is not int or not 1 <= lanes <= 16:
        raise ValueError('invalid hardware lane capacity')
    if (type(matrix_columns) is not int
            or not 1 <= matrix_columns <= UNIFIED_FABRIC['matrix_columns']):
        raise ValueError('invalid hardware column capacity')
    if type(local_words) is not int or not 1 <= local_words <= 65536:
        raise ValueError('invalid scratchpad capacity')
    initialized = set()                            # on either side
    sides = 1
    program = []
    for index, instr in enumerate(schedule):
        op = instr.op
        if op not in _HARDWARE_OPCODES:
            raise ValueError(f'{op} is unsupported by hardware v1')
        word = _HARDWARE_OPCODES[op] | ((index % 256) << 8)
        meta = instr.meta
        if op == 'CONFIG_UPDATE':
            if set(meta) != {'config'}:
                raise ValueError('CONFIG_UPDATE requires a hardware configuration')
            config = meta['config']
            if (not legal_config(config) or config.active_columns > matrix_columns
                    or config.active_lanes > lanes
                    or config.tile_log2 != 0 or config.precision != 'int8'):
                raise ValueError('configuration is unsupported by hardware v1')
            word |= kind7_word(config, max_columns=matrix_columns) << 16
        elif op == 'LANE_MODE':
            mode, = _hardware_fields(meta, ('mode',), (3,))
            if mode not in LANE_MODES.values():
                raise ValueError('unknown lane mode')
            sides = {LANE_MODES[name]: count for name, count in MODE_SIDES.items()}.get(mode, 1)
            word |= mode << 16
        elif op in ('DMA_LOAD', 'DMA_STORE', 'PREFETCH'):
            address, base, count = _hardware_fields(meta, ('address', 'local', 'words'),
                                                   (32, 16, 16))
            if address % 4 or not count or address + 4 * count > 2**32:
                raise ValueError('invalid AXI word range')
            region = _hardware_region(base, count, local_words)
            if op != 'DMA_STORE':
                initialized.update(region)
            elif not initialized.issuperset(region):
                raise ValueError('DMA_STORE reads uninitialized scratchpad words')
            word |= (address << 16) | (base << 48) | (count << 64)
        elif op == 'STREAM_GEMV':
            fields = ('address', 'activation', 'output', 'rows', 'columns', 'tokens')
            address, activation, output, rows, columns, tokens = _hardware_fields(
                meta, fields, (32, 16, 16, 16, 16, 8))
            if (not rows or not columns or columns > STREAM_MAX_COLUMNS
                    or not 1 <= tokens <= stream_tokens or address % stream_bytes):
                raise ValueError('invalid streamed matrix shape or alignment')
            beats = rows * -(-columns // stream_bytes)
            if address + beats * stream_bytes > 2**32:
                raise ValueError('streamed weights exceed the AXI address space')
            stride = (columns + 3) // 4
            inputs = set(_hardware_region(activation, tokens * stride, local_words))
            outputs = _hardware_region(output, tokens * rows, local_words)
            if not initialized.issuperset(inputs) or not inputs.isdisjoint(outputs):
                raise ValueError('invalid streamed matrix scratchpad dependencies')
            initialized.update(outputs)
            word |= (address << 16) | (activation << 48) | (output << 64)
            word |= (rows << 80) | (columns << 96) | (tokens << 112)
        elif op == 'STREAM_GEMV_Q16':
            fields = ('address', 'activation', 'output', 'rows', 'columns', 'step', 'tokens')
            merge = meta.get('merge', False)       # inputs 0 and 1, 2 and 3 leave their sum (ADR-0022)
            pick = meta.get('pick', False)         # rows: groups, columns: the quick inputs (ADR-0024)
            meta = {name: value for name, value in meta.items() if name not in ('merge', 'pick')}
            address, activation, output, rows, columns, step, tokens = _hardware_fields(
                meta, fields, (32, 16, 16, 16, 16, 16, 8))
            if pick:
                if (merge or stream_bytes != 1024 or not 0 < rows <= 4095 or tokens not in (1, 2, 3) or tokens % sides or address % 2048
                        or address + rows * 144 * 1024 > 2**32):
                    raise ValueError('invalid pick')
                behind = tokens // sides
                inputs = set(_hardware_region(activation, behind * 256, local_words))
                inputs.update(_hardware_region(columns, behind * 64, local_words))
                inputs.update(_hardware_region(step, behind, local_words))
                outputs = _hardware_region(output, tokens, local_words)
                if not initialized.issuperset(inputs) or not inputs.isdisjoint(outputs):
                    raise ValueError('invalid pick scratchpad dependencies')
                initialized.update(outputs)
                word |= ((address | 1 << 4 | (tokens - 1)) << 16) | (activation << 48) | (output << 64)
                word |= (rows << 80) | (columns << 96) | (step << 112)
                program.append(word)
                continue
            if (not rows or not columns or columns > STREAM_MAX_COLUMNS
                    or not 1 <= tokens <= min(stream_tokens, 8) or address % max(8, stream_bytes)):
                raise ValueError('invalid fused streamed matrix shape or alignment')
            group = stream_bytes // 4
            beats = rows * -(-columns // stream_bytes) + -(-rows // group)
            if address + beats * stream_bytes > 2**32:
                raise ValueError('streamed weights exceed the AXI address space')
            stride = (columns + 3) // 4
            if tokens % sides:
                raise ValueError('sides in step need equally many inputs')
            behind = tokens // sides                   # inputs behind each other on a side
            if merge and (behind != 2 or stream_bytes < 1024):
                raise ValueError('a merging pass takes two inputs a side')
            if tokens > 4 and not merge and stream_bytes >= 1024:
                raise ValueError('a wide pass over more than four inputs has to merge')
            inputs = set(_hardware_region(activation, behind * stride, local_words))
            inputs.update(_hardware_region(step, behind, local_words))
            outputs = _hardware_region(output, (1 if merge else behind) * rows, local_words)
            if not initialized.issuperset(inputs) or not inputs.isdisjoint(outputs):
                raise ValueError('invalid fused streamed matrix scratchpad dependencies')
            initialized.update(outputs)
            word |= ((address | bool(merge) << 3 | (tokens - 1)) << 16) | (activation << 48) | (output << 64)
            word |= (rows << 80) | (columns << 96) | (step << 112)
        elif op in ('DMA_GATHER', 'HEAD_GATHER'):
            address, base, count, index, limit = _hardware_fields(
                meta, ('address', 'local', 'words', 'index', 'limit'), (32, 16, 16, 16, 32))
            end = address + 4 * count * limit
            if op == 'HEAD_GATHER':
                if stream_bytes < 8 or address % stream_bytes or 4 * count % stream_bytes:
                    raise ValueError('unaligned tied head')
                end += -(-limit // (stream_bytes // 4)) * stream_bytes
            if address % 4 or not count or not limit or end > 2**32:
                raise ValueError('invalid gather table')
            if index not in initialized:
                raise ValueError('gather index is uninitialized')
            region = _hardware_region(base, count, local_words)
            if index in region:
                raise ValueError('gather destination overwrites its index')
            initialized.update(region)
            word |= (address << 16) | (base << 48) | (count << 64) | (index << 80) | (limit << 96)
        elif op == 'COUNTER_SNAPSHOT':
            if 'hbm_lanes' in meta:
                base, width = _hardware_fields(meta, ('local', 'hbm_lanes'), (16, 6))
                names = lane_counter_names(width)
                word |= width << 16
            else:
                (base,) = _hardware_fields(meta, ('local',), (16,))
                names = COUNTER_NAMES
            initialized.update(_hardware_region(base, 2 * len(names), local_words))
            word |= base << 48
        elif op in ('GEMM', 'GEMV'):
            fields = ('activation', 'weight', 'output', 'rows', 'columns')
            if op == 'GEMM':
                fields += ('batch',)
            activation, weight, output, rows, columns, *batches = _hardware_fields(
                meta, fields, (16,) * len(fields))
            batch = batches[0] if batches else 1
            if not rows or not columns or not batch:
                raise ValueError('matrix dimensions must be positive')
            stride = (columns + 3) // 4
            inputs = set(_hardware_region(activation, batch * stride, local_words))
            inputs.update(_hardware_region(weight, rows * stride, local_words))
            outputs = _hardware_region(output, batch * rows, local_words)
            if not initialized.issuperset(inputs) or not inputs.isdisjoint(outputs):
                raise ValueError('invalid matrix scratchpad dependencies')
            initialized.update(outputs)
            word |= (activation << 16) | (weight << 32) | (output << 48)
            word |= (rows << 64) | (columns << 80)
            if batches:
                word |= batch << 96
        elif op == 'SEQ_CFG':
            layer, field, value = _hardware_fields(meta, ('layer', 'field', 'value'), (8, 8, 64))
            word |= (layer << 16) | (field << 24) | (value << 32)
        elif op == 'SEQ_SEED':
            block, = _hardware_fields(meta, ('block',), (16,))
            word |= block << 16
        elif op == 'SEQ_OPEN':
            sequence, blocks = _hardware_fields(meta, ('sequence', 'blocks'), (8, 16))
            if not sequence or not blocks:
                raise ValueError('sequence and reservation must be nonzero')
            word |= (sequence << 16) | (blocks << 24)
        elif op in ('SEQ_SPILL', 'SEQ_RESTORE'):
            layer, sequence, positions, address = _hardware_fields(
                meta, ('layer', 'sequence', 'positions', 'address'), (8, 8, 24, 37))
            if not sequence or not positions or not 16 << 30 <= address < 80 << 30 or address % stream_bytes:
                raise ValueError('invalid migration extent')
            word |= (layer << 16) | (sequence << 24) | (positions << 32) | (address << 56)
        elif op == 'SEQ_COPY' and 'destination_layer' in meta:
            layer, destination = _hardware_fields(meta, ('layer', 'destination_layer'), (8, 8))
            if layer == destination:
                raise ValueError('STATE snapshot needs distinct layers')
            word |= (layer << 16) | (destination << 32)
        elif op == 'SEQ_COPY':
            layer, source, sequence, positions = _hardware_fields(
                meta, ('layer', 'source', 'sequence', 'positions'), (8, 8, 8, 24))
            if not source or not sequence or source == sequence or not positions:
                raise ValueError('copy needs distinct owners and a nonempty prefix')
            word |= (layer << 16) | (source << 24) | (sequence << 32) | (positions << 40)
        elif op == 'SEQ_CLOSE':
            sequence, = _hardware_fields(meta, ('sequence',), (8,))
            if not sequence:
                raise ValueError('cannot release the contiguous sequence')
            word |= sequence << 16
        elif op == 'SEQ_PREFETCH':
            layer, beats, sequence = _hardware_fields({'sequence': 0, **meta},
                ('layer', 'beats', 'sequence'), (8, 8, 8))
            if not 1 <= beats <= 8:
                raise ValueError('invalid sequence prefetch length')
            word |= (layer << 16) | (beats << 24) | (sequence << 32)
        elif op in ('SEQ_READ', 'SEQ_WRITE'):
            layer, local, words = _hardware_fields(meta, ('layer', 'local', 'words'), (8, 16, 16))
            region = _hardware_region(local, words, local_words)
            if not words or (op == 'SEQ_WRITE' and not initialized.issuperset(region)):
                raise ValueError('invalid STATE scratch dependency')
            if op == 'SEQ_READ':
                initialized.update(region)
            word |= (layer << 16) | (local << 24) | (words << 40)
        elif op in ('SEQ_COMMIT', 'SEQ_ROLLBACK'):
            layer, sequence = _hardware_fields({'sequence': 0, **meta}, ('layer', 'sequence'), (8, 8))
            word |= (layer << 16) | (sequence << 24)
        elif op == 'SEQ_APPEND':
            layer, position, key, value, words, sequence, speculative = _hardware_fields(
                {'sequence': 0, 'speculative': 0, **meta},
                ('layer', 'position', 'key', 'value', 'words', 'sequence', 'speculative'),
                (8, 24, 16, 16, 16, 8, 1))
            if speculative and not sequence:
                raise ValueError('speculation requires a paged sequence')
            word |= (sequence << 80) | (speculative << 88)
            regions = [_hardware_region(key, words, local_words),
                       _hardware_region(value, words, local_words)]
            if not words or any(not initialized.issuperset(region) for region in regions):
                raise ValueError('invalid sequence append scratchpad dependencies')
            word |= (layer << 16) | (position << 24) | (key << 48) | (value << 64)
        elif op == 'SEQ_ATTEND':
            meta = dict(meta)
            packed = meta.pop('packed', 0)                       # words of a packed cache entry
            together = meta.pop('heads', 1)                      # heads that follow each other (ADR-0025)
            if 'queries' in meta:
                if 'pair' in meta or type(meta['queries']) is not int or not 1 <= meta['queries'] <= 8:
                    raise ValueError('invalid sequence query group')
                group = meta.pop('queries')
            else:
                group = None
            layer, head, query, output, table, positions, pair, sequence = _hardware_fields(
                {'pair': 0, 'sequence': 0, **meta},
                ('layer', 'head', 'query', 'output', 'table', 'positions', 'pair', 'sequence'),
                (8, 8, 16, 16, 16, 24, 1, 8))
            word |= sequence << 104
            if packed and (group or 1 + pair) > 2:
                raise ValueError('an 8-bit cache serves two queries at a time')
            # A head's key shifts and value shifts, or the exponential.
            if type(together) is not int or not 1 <= together <= 16 or together > 1 and (not packed or sequence):
                raise ValueError('several heads an attend need the 8-bit cache and sequence 0')
            table_words = packed + together * head_dim // 4 if packed else 4097
            queries = group if group is not None else 1 + pair
            word |= (queries - 1) << 112 | (together - 1) << 116
            queries *= together
            inputs = [_hardware_region(query, head_dim * queries, local_words),
                      _hardware_region(table, table_words, local_words)]
            result = _hardware_region(output, head_dim * queries, local_words)
            if (not positions or any(not initialized.issuperset(region) for region in inputs)
                    or any(_overlaps(region, result) for region in inputs)):
                raise ValueError('invalid sequence attention scratchpad dependencies')
            initialized.update(result)
            word |= ((layer << 16) | (head << 24) | (query << 32) | (output << 48)
                     | (table << 64) | (positions << 80))
        elif op in ('ATTENTION', 'CACHE_READ', 'CACHE_WRITE') or (
                op == 'VECTOR_OP' and meta.get('op') in _TRANSFORMERS):
            payload, inputs, outputs = _transform_payload(op, meta, local_words, head_dim)
            if (any(not initialized.issuperset(region) for region in inputs)
                    or any(_overlaps(region, output) and not (
                        meta.get('op') == 'scaled_residual' and i == 0 and region == output)
                           for i, region in enumerate(inputs) for output in outputs)
                    or len(outputs) == 2 and _overlaps(*outputs)):
                raise ValueError('invalid transformer scratchpad dependencies')
            initialized.update(*outputs)
            word |= payload
        elif op == 'VECTOR_OP':
            vector_op = meta.get('op')
            fields = {key: value for key, value in meta.items() if key != 'op'}
            if vector_op == 'argmax':
                fields.setdefault('offset', 0)
                fields.setdefault('slot', 0)
                two = fields.pop('two', False)     # every side's best two and their difference (ADR-0027)
                source, output, count, offset, slot = _hardware_fields(
                    fields, ('source', 'output', 'count', 'offset', 'slot'), (16, 16, 16, 32, 2))
                if offset + count >= 2**32:
                    raise ValueError('argmax vocabulary overflow')
                if two and (offset or slot or count < 2):
                    raise ValueError('a pair of maxima takes one whole vector')
                word |= (offset << 72) | (slot << 104) | (bool(two) << 106)
                output_count = 9 if two else 1
                word |= 1 << 16
            elif vector_op == 'requantize':
                source, output, count, multiplier, shift = _hardware_fields(
                    fields, ('source', 'output', 'count', 'multiplier', 'shift'),
                    (16, 16, 16, 31, 6))
                if not multiplier:
                    raise ValueError('requantization multiplier must be positive')
                output_count = (count + 3) // 4
                word |= (2 << 16) | (multiplier << 72) | (shift << 103)
            else:
                raise ValueError('unsupported vector operation in hardware v1')
            inputs = _hardware_region(source, count, local_words)
            outputs = _hardware_region(output, output_count, local_words)
            if not count or not set(inputs).isdisjoint(outputs) or not initialized.issuperset(inputs):
                raise ValueError('invalid vector scratchpad dependencies')
            initialized.update(outputs)
            word |= (source << 24) | (output << 40) | (count << 56)
        elif meta:
            raise ValueError('SYNC accepts no fields in hardware v1')
        program.append(word)
    return tuple(program)


_TRANSFORMERS = {
    'embed': 3, 'rmsnorm': 4, 'rope': 5, 'residual': 6, 'swiglu': 7,
    'scaled_requantize': 10, 'scaled_quantize': 11, 'scaled_rmsnorm': 12,
    'scaled_rope': 13, 'scaled_residual': 14, 'scaled_swiglu': 15, 'scaled_remainder': 17, 'restore_embedding': 18,
    'kv_pack': 19, 'scaled_head_rmsnorm': 20, 'scaled_highlow': 21,
}


def _transform_payload(op, meta, capacity, head_dim):
    fields = {key: value for key, value in meta.items() if key != 'op'}
    vector = op == 'VECTOR_OP'
    scaled_attention = op == 'ATTENTION' and meta.get('op') == 'scaled_attention'
    if vector:
        subtype = _TRANSFORMERS[meta['op']]
    elif op == 'ATTENTION':
        subtype = 16 if scaled_attention else 9
    else:
        subtype = 8
    names = ('source', 'output', 'count', 'auxiliary', 'extra', 'table')
    if subtype in (16, 21):
        expected = names
    elif subtype in (3, 9, 10, 12, 15, 18, 20):
        expected = names[:5]
    else:
        expected = names[:4] if vector and subtype != 17 else names[:3]
    values = _hardware_fields(fields if vector or scaled_attention else meta, expected, (16,) * len(expected))
    source, output, count, auxiliary, extra, table = (*values, *([0] * (6 - len(values))))
    head_words = head_dim // 4
    if (not count or (subtype == 3 and not extra)
            or (subtype in (9, 16) and count > 4096)
            or (subtype == 5 and count % head_words)
            or (subtype == 13 and count % head_dim)
            or (subtype == 20 and (count % head_dim or count > 16 * head_dim))
            or (subtype == 21 and count > 4096)):
        raise ValueError('invalid transformer shape')
    inputs = []
    additional_outputs = []
    output_count = count
    if subtype == 3:
        inputs = [(source, count * extra), (auxiliary, 1)]
    elif subtype == 10:
        inputs = [(source, count), (auxiliary, count), (extra, 1)]
    elif subtype == 11:
        inputs = [(source, count)]
        output_count = (count + 3) // 4
        additional_outputs.append(_hardware_region(auxiliary, 1, capacity))
    elif subtype == 12:
        inputs = [(source, count), (auxiliary, count), (extra, 1)]
    elif subtype == 20:
        inputs = [(source, count), (auxiliary, head_dim), (extra, 1)]
    elif subtype == 21:                            # high parts and step, low parts and step
        inputs = [(source, count)]
        output_count = (count + 3) // 4
        additional_outputs += [_hardware_region(auxiliary, 1, capacity), _hardware_region(extra, output_count, capacity),
                               _hardware_region(table, 1, capacity)]
        written = sorted([(output, output_count), (auxiliary, 1), (extra, output_count), (table, 1)])
        if any(first + words > second for (first, words), (second, _) in zip(written, written[1:])):
            raise ValueError('high and low parts overlap')
    elif subtype == 13:
        inputs = [(source, count), (auxiliary, head_dim)]
    elif subtype == 18:
        if count % 4:
            raise ValueError('incomplete packed embedding')
        inputs = [(source, count // 4), (auxiliary, count // 4), (extra, 1)]
    elif subtype == 14:
        inputs = [(source, count), (auxiliary, count)]
    elif subtype == 19:
        if count % 4:
            raise ValueError('incomplete packed cache entry')
        inputs = [(source, count), (auxiliary, count // 4)]
        output_count = count // 4
    elif subtype == 15:
        inputs = [(source, count), (auxiliary, count), (extra, 4097)]
    elif subtype == 16:
        inputs = [(source, head_dim), (auxiliary, count * head_dim),
                  (extra, count * head_dim), (table, 4097)]
        output_count = head_dim
    elif subtype == 9:
        inputs = [(source, head_words), (auxiliary, count * head_words), (extra, count * head_words)]
        output_count = head_words
    else:
        inputs = [(source, count)]
        if subtype in (4, 5, 6, 7):
            auxiliary_count = 2 * count if subtype == 4 else 2 * head_words if subtype == 5 else count
            inputs.append((auxiliary, auxiliary_count))
    payload = ((subtype << 16) | (source << 24) | (output << 40) | (count << 56)
               | (auxiliary << 72) | (extra << 88) | (table << 104))
    regions = [_hardware_region(base, size, capacity) for base, size in inputs]
    return payload, regions, [_hardware_region(output, output_count, capacity), *additional_outputs]


def _hardware_fields(meta, names, widths):
    if set(meta) != set(names):
        raise ValueError(f'expected hardware fields {names}')
    values = tuple(meta[name] for name in names)
    if any(type(value) is not int or not 0 <= value < 2**width
           for value, width in zip(values, widths)):
        raise ValueError('hardware field is out of range')
    return values


def _hardware_region(base, count, capacity):
    if base + count > capacity:
        raise ValueError('hardware scratchpad range exceeds capacity')
    return range(base, base + count)


def _overlaps(left, right):
    return left.start < right.stop and right.start < left.stop


def lower_vocab_projection(graph, config, *, activation_address, weight_address,
                           output_address, token_address=None):
    """Lower the decode graph's INT32 vocabulary projection to hardware v1."""
    if graph.attributes.get('phase') != 'decode' or graph.attributes.get('batch') != 1:
        raise ValueError('hardware v1 projection requires batch-one decode')
    heads = [node for node in graph.nodes if node.op == 'lm_head']
    if len(heads) != 1:
        raise ValueError('expected one vocabulary projection')
    head = heads[0]
    rows = head.meta['vocab']
    columns = graph.attributes['d_model']
    activation_words = (columns + 3) // 4
    weight_base = activation_words
    weight_words = rows * activation_words
    output_base = weight_base + weight_words
    schedule = [
        Instr('CONFIG_UPDATE', 'fabric', {'config': config}),
        Instr('DMA_LOAD', head.inputs[0], {
            'address': activation_address, 'local': 0, 'words': activation_words,
        }),
        Instr('DMA_LOAD', head.name + '_weights', {
            'address': weight_address, 'local': weight_base, 'words': weight_words,
        }),
        Instr('GEMV', head.name, {
            'activation': 0, 'weight': weight_base, 'output': output_base,
            'rows': rows, 'columns': columns,
        }),
        Instr('DMA_STORE', head.outputs[0], {
            'address': output_address, 'local': output_base, 'words': rows,
        }),
    ]
    if token_address is not None:
        selectors = [node for node in graph.nodes
                     if node.op == 'argmax' and node.inputs == head.outputs]
        if len(selectors) != 1:
            raise ValueError('expected one greedy selector consuming the vocabulary projection')
        selector = selectors[0]
        token_base = output_base + rows
        schedule.extend([
            Instr('VECTOR_OP', selector.name, {'op': 'argmax', 'source': output_base,
                                               'output': token_base, 'count': rows}),
            Instr('DMA_STORE', selector.outputs[0], {
                'address': token_address, 'local': token_base, 'words': 1,
            }),
        ])
    schedule.append(Instr('SYNC', 'end', {}))
    return schedule

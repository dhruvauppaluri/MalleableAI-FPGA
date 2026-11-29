from .fabric import kind7_word, legal_config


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
}


def emit_hardware_v1(schedule, *, lanes=4, local_words=256):
    """Encode an explicit, in-order AXI/GEMV schedule into 128-bit words."""
    if type(lanes) is not int or not 1 <= lanes <= 16:
        raise ValueError('invalid hardware lane capacity')
    if type(local_words) is not int or not 1 <= local_words <= 65536:
        raise ValueError('invalid scratchpad capacity')
    initialized = set()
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
            if (not legal_config(config) or config.active_columns != 1
                    or config.active_lanes > lanes or config.exec_mode != 'gemv'
                    or config.tile_log2 != 0 or config.precision != 'int8'):
                raise ValueError('configuration is unsupported by hardware v1')
            word |= kind7_word(config) << 16
        elif op in ('DMA_LOAD', 'DMA_STORE'):
            address, base, count = _hardware_fields(meta, ('address', 'local', 'words'),
                                                   (32, 16, 16))
            if address % 4 or not count or address + 4 * count > 2**32:
                raise ValueError('invalid AXI word range')
            region = _hardware_region(base, count, local_words)
            if op == 'DMA_LOAD':
                initialized.update(region)
            elif not initialized.issuperset(region):
                raise ValueError('DMA_STORE reads uninitialized scratchpad words')
            word |= (address << 16) | (base << 48) | (count << 64)
        elif op == 'GEMV':
            activation, weight, output, rows, columns = _hardware_fields(
                meta, ('activation', 'weight', 'output', 'rows', 'columns'), (16,) * 5)
            if not rows or not columns:
                raise ValueError('GEMV dimensions must be positive')
            stride = (columns + 3) // 4
            inputs = set(_hardware_region(activation, stride, local_words))
            inputs.update(_hardware_region(weight, rows * stride, local_words))
            outputs = _hardware_region(output, rows, local_words)
            if not initialized.issuperset(inputs) or not inputs.isdisjoint(outputs):
                raise ValueError('invalid GEMV scratchpad dependencies')
            initialized.update(outputs)
            word |= (activation << 16) | (weight << 32) | (output << 48)
            word |= (rows << 64) | (columns << 80)
        elif meta:
            raise ValueError('SYNC accepts no fields in hardware v1')
        program.append(word)
    return tuple(program)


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

"""Generate hardware command streams consumed by v2_axi_top_tb."""
from compiler.codegen import emit_hardware_v1, lower_vocab_projection
from compiler.fabric import FabricConfig
from compiler.frontend import from_transformer_spec
from compiler.isa import Instr


def commands(width, vocab, lanes, matrix_columns, *, token_address=None):
    graph = from_transformer_spec(dict(
        family='tiny-dense', n_layers=1, d_model=width, n_heads=1, n_kv_heads=1,
        head_dim=width, d_ff=2 * width, vocab=vocab, seq=1, batch=1, phase='decode',
    ))
    config = FabricConfig(active_columns=matrix_columns, active_lanes=lanes, exec_mode='gemv')
    return lower_vocab_projection(
        graph, config, activation_address=0xffc, weight_address=0x1100,
        output_address=0x1ffc, token_address=token_address,
    )


def overlap_commands():
    configure, activation, weights, dot, store, sync = commands(17, 9, 16, 1)
    prefetch = Instr('PREFETCH', 'next_weights', {'address': 0x1300, 'local': 80, 'words': 45})
    next_dot = Instr('GEMV', 'next_projection', {**dot.meta, 'weight': 80})
    return [configure, activation, weights, prefetch, dot, next_dot, store, sync]


def greedy_and_requant_commands():
    schedule = commands(5, 4, 3, 1, token_address=0x2200)
    logits = schedule[3].meta['output']
    packed = schedule[6].meta['local'] + 1
    schedule[-1:-1] = [
        Instr('VECTOR_OP', 'pack_projection', {
            'op': 'requantize', 'source': logits, 'output': packed,
            'count': 3, 'multiplier': 1, 'shift': 1,
        }),
        Instr('DMA_STORE', 'packed_projection', {'address': 0x2204, 'local': packed, 'words': 1}),
        Instr('DMA_LOAD', 'next_projection_weights', {
            'address': 0x2300, 'local': packed + 1, 'words': 1,
        }),
        Instr('GEMV', 'next_projection', {
            'activation': packed, 'weight': packed + 1, 'output': packed + 2,
            'rows': 1, 'columns': 3,
        }),
        Instr('DMA_STORE', 'next_projection', {
            'address': 0x2208, 'local': packed + 2, 'words': 1,
        }),
        Instr('CACHE_READ', 'cache_copy', {'source': packed, 'output': packed + 3, 'count': 1}),
        Instr('DMA_STORE', 'cache_copy', {'address': 0x220c, 'local': packed + 3, 'words': 1}),
    ]
    return schedule


def gemm_commands():
    config = FabricConfig(active_columns=2, active_lanes=3, exec_mode='gemm')
    return [
        Instr('CONFIG_UPDATE', 'fabric', {'config': config}),
        Instr('DMA_LOAD', 'activation', {'address': 0x2300, 'local': 0, 'words': 4}),
        Instr('DMA_LOAD', 'weights', {'address': 0x1100, 'local': 4, 'words': 4}),
        Instr('GEMM', 'projection', {'activation': 0, 'weight': 4, 'output': 8,
                                     'rows': 2, 'columns': 5, 'batch': 2}),
        Instr('DMA_STORE', 'projection', {'address': 0x2400, 'local': 8, 'words': 4}),
        Instr('SYNC', 'end', {}),
    ]


if __name__ == '__main__':
    fixtures = (
        emit_hardware_v1(commands(5, 2, 3, 1)),
        emit_hardware_v1(commands(17, 9, 16, 8), lanes=16, matrix_columns=8),
        emit_hardware_v1(overlap_commands(), lanes=16),
        emit_hardware_v1(greedy_and_requant_commands()),
        emit_hardware_v1(gemm_commands(), matrix_columns=8),
    )
    for fixture in fixtures:
        for word in fixture:
            print(f'{word:032x}')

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


if __name__ == '__main__':
    fixtures = (
        emit_hardware_v1(commands(5, 2, 3, 1)),
        emit_hardware_v1(commands(17, 9, 16, 8), lanes=16, matrix_columns=8),
        emit_hardware_v1(overlap_commands(), lanes=16),
        emit_hardware_v1(commands(5, 4, 3, 1, token_address=0x2200)),
    )
    for fixture in fixtures:
        for word in fixture:
            print(f'{word:032x}')

"""Generate the hardware command stream consumed by v2_axi_top_tb."""
from compiler.codegen import emit_hardware_v1
from compiler.fabric import FabricConfig
from compiler.isa import Instr


def commands():
    config = FabricConfig(active_columns=1, active_lanes=3, exec_mode='gemv')
    return [
        Instr('CONFIG_UPDATE', 'fabric', {'config': config}),
        Instr('DMA_LOAD', 'activation', {'address': 0xffc, 'local': 0, 'words': 2}),
        Instr('DMA_LOAD', 'weights', {'address': 0x1100, 'local': 4, 'words': 4}),
        Instr('GEMV', 'projection', {'activation': 0, 'weight': 4, 'output': 8,
                                     'rows': 2, 'columns': 5}),
        Instr('DMA_STORE', 'projection', {'address': 0x1ffc, 'local': 8, 'words': 2}),
        Instr('SYNC', 'end', {}),
    ]


if __name__ == '__main__':
    for word in emit_hardware_v1(commands()):
        print(f'{word:032x}')

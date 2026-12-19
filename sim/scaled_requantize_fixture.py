"""Exercise compiler scale restoration through AXI load, execute and store."""
import argparse
from pathlib import Path
from compiler.codegen import emit_hardware_v1
from compiler.decoder import DecoderProgram
from compiler.isa import Instr
from sim.v2_decoder_fixture import write_fixture


def fixture(prefix):
    values = [3, -3, 2147483647, -2147483648,
              536870912, 536870912, 1073741824, 1073741824, 1]
    instructions = [
        Instr('DMA_LOAD', 'inputs', dict(address=0, local=0, words=9)),
        Instr('VECTOR_OP', 'scale', dict(op='scaled_requantize', source=0,
              output=12, count=4, auxiliary=4, extra=8)),
        Instr('DMA_STORE', 'output', dict(address=36, local=12, words=4)),
        Instr('SYNC', 'complete', {}),
    ]
    program = DecoderProgram(emit_hardware_v1(instructions, local_words=256),
                             tuple(v & 0xffffffff for v in values + [0]*4),
                             {'scale': (9, 4)}, 16)
    write_fixture(prefix, program, {'scale': [2, -2, 2147483647, -2147483648]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path, nargs='?', default=Path('build/scaled_requantize_fixture'))
    fixture(parser.parse_args().prefix)

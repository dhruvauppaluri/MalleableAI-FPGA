"""Exercise FULL sequence reads at and immediately below score capacity."""
import sys
from pathlib import Path
from compiler.codegen import emit_hardware_v1
from compiler.decoder import DecoderProgram
from sim.arith_fixture import Builder
from sim.v2_decoder_fixture import write_fixture


def generate(prefix, capacity):
    b = Builder(8, 298, seq_engine=True)
    b.model.spec['score_words'] = capacity
    for length in (capacity - 1, capacity):
        if not b.attention(length):
            raise AssertionError(length)
    words = emit_hardware_v1(b.schedule, lanes=16, matrix_columns=8,
                             local_words=b.high, head_dim=8)
    write_fixture(prefix, DecoderProgram(words, tuple(b.memory), b.observations, b.high), b.expected)


if __name__ == '__main__':
    generate(Path(sys.argv[1]), int(sys.argv[2]))

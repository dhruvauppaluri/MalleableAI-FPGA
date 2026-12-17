"""Dense local/global operator exercise, independent of pretrained checkpoints."""
import argparse
from pathlib import Path

from sim.arith_fixture import Builder
from sim.scaled_decoder_fixture import make_fixture
from sim.v2_decoder_fixture import write_fixture
from tests.test_fabric_decode import _spec, synthetic_weights
from compiler.codegen import emit_hardware_v1
from compiler.decoder import DecoderProgram
from compiler.scaled_integer import ScaledIntegerDecoder


def generate(directory):
    spec = _spec(n_layers=2, d_model=64, n_heads=2, n_kv_heads=1, head_dim=256,
                 d_ff=128, vocab=32, seq=9, qk_norm=True, rope_layout='half_split',
                 layer_rope_theta=[10000., 1000000.], sliding_window=4,
                 layer_types=['sliding_attention', 'full_attention'],
                 embedding_scale=8., norm_gain_offset=1., activation='geglu',
                 tie_word_embeddings=True)
    weights = synthetic_weights(spec)
    del weights['lm_head.weight']
    make_fixture(directory / 'local_global', spec, weights, [1, 5, 9, 3, 2, 7], 3,
                 stream_bytes=32, seq_engine=True, telemetry=True)
    make_fixture(directory / 'partial', dict(spec, partial_rotary_factor=0.25), weights,
                 [1, 5, 9, 3, 2, 7], 3, stream_bytes=32, seq_engine=True, telemetry=True)
    # Use the gated datapath with the GELU table across signed boundaries.
    builder = Builder(256, 793)
    builder.model.gate_table = ScaledIntegerDecoder(spec, weights).gate_table
    builder.memory[:4097] = builder.model.gate_table.tolist()
    while builder.cases < 256:
        builder.swiglu()
    commands = emit_hardware_v1(builder.schedule, lanes=16, matrix_columns=8,
                                local_words=builder.high, head_dim=256)
    program = DecoderProgram(commands, tuple(builder.memory), builder.observations, builder.high)
    write_fixture(directory / 'geglu', program, builder.expected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    generate(parser.parse_args().directory)

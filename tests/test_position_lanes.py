"""Two position lanes (ADR-0021) and the batched commands (ADR-0022): what the compiler emits."""
from collections import Counter
import unittest

from compiler.codegen import LANE_MODES, emit_hardware_v1
from compiler.fabric import FabricConfig
from compiler.isa import Instr
from compiler.scaled_decoder import compile_scaled_decoder
from sim.scaled_decoder_fixture import byte_cache
from tests.test_fabric_decode import _spec, synthetic_weights

CONFIG = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
STREAM, VECTOR, ATTEND, MODE, SYNC = 15, 7, 17, 31, 5


def build(turns, sides=2, batched=True, shape=dict(d_ff=32, n_heads=2, n_kv_heads=1), **options):
    spec = _spec(n_layers=2, d_model=64, head_dim=32, vocab=32, seq=8, **shape)
    spec.update(qk_norm=True, residual_projection=True, weight_correction=False)
    weights = synthetic_weights(spec)
    byte_cache(spec, weights, [1, 7, 11, 3], 4)
    options = {'pass_inputs': 4, **options}
    return compile_scaled_decoder(spec, weights, [[1, 7, 11, 3]], [4], CONFIG, stream_bytes=1024, seq_engine=True,
                                  capture_logits=False, turns=turns, sides=sides, batched=batched, **options)


def steps(program):
    """The commands of every step, up to its SYNC."""
    out = [[]]
    for command in program.commands:
        out[-1].append(command)
        if command & 255 == SYNC:
            out.append([])
    return out[:-1]


PROMPT = [[(0, 2)], [(0, 2)]]
PLAIN = PROMPT + [[(0, 1)]] * 4
GUESSES = PROMPT + [[(0, 1, 5)], [(0, 2, 6)], [(0, 1)]]


class PositionLaneTests(unittest.TestCase):
    def test_a_pair_issues_the_work_of_one_position(self):
        pair, single = (Counter(c & 255 for c in step) for step in (steps(build(GUESSES))[2], steps(build(PLAIN))[2]))
        for opcode in (STREAM, ATTEND):
            self.assertEqual(pair[opcode], single[opcode])
        self.assertEqual(pair[VECTOR], single[VECTOR] + 1)  # the second position picks a token too
        self.assertEqual(single[MODE], 1)                   # back from the prompt's pairs

    def test_a_pass_of_a_pair_takes_all_four_inputs(self):
        widths = [[(c >> 16 & 7) + 1 for c in step if c & 255 == STREAM][:-1] for step in steps(build(GUESSES))]
        self.assertEqual({w for step in widths[:4] for w in step}, {4})
        self.assertEqual(set(widths[4]), {2})

    def test_observations_do_not_depend_on_the_sides(self):
        names = [set(build(GUESSES, sides=s, batched=b).observations) for s in (1, 2) for b in (False, True)]
        self.assertTrue(all(n == names[0] for n in names))

    def test_two_sides_need_less_scratch(self):
        self.assertLess(build(PLAIN).scratch_words, build(PLAIN, sides=1).scratch_words)

    def test_batched_commands_replace_many(self):
        self.assertLess(len(build(PLAIN).commands), len(build(PLAIN, batched=False).commands))

    def test_joined_passes(self):
        whole = dict(d_ff=256, n_heads=8, n_kv_heads=8)             # rows in whole scale groups of 256
        apart, joined = (build(GUESSES, shape=whole, joined=j) for j in (False, True))
        self.assertEqual(apart.memory, joined.memory)
        self.assertEqual(set(apart.observations), set(joined.observations))
        rows = [[c >> 80 & 0xffff for c in steps(p)[2] if c & 255 == STREAM][:-1] for p in (apart, joined)]
        self.assertEqual(rows, [[256, 256, 256, 64, 256, 256, 64] * 2, [768, 64, 512, 64] * 2])

    def test_passes_stay_apart_where_rows_do_not_fill_groups(self):
        streams = [sum(c & 255 == STREAM for c in build(GUESSES, joined=j).commands) for j in (False, True)]
        self.assertEqual(*streams)

    def test_one_attend_for_all_heads(self):
        shape = dict(d_ff=32, n_heads=8, n_kv_heads=4)
        apart, spans = (build(GUESSES, shape=shape, spans=s) for s in (False, True))
        self.assertEqual(apart.memory, spans.memory)
        self.assertEqual(set(apart.observations), set(spans.observations))
        for many, one in zip(steps(apart), steps(spans)):
            many, one = ([c for c in step if c & 255 == ATTEND] for step in (many, one))
            self.assertEqual(len(many), 4 * len(one))
            self.assertEqual([c >> 24 << 24 for c in one], [c >> 24 << 24 | 3 << 116 for c in many[::4]])

    def test_illegal_builds(self):
        for options in (dict(sides=3), dict(pass_inputs=2), dict(batched=False, joined=True),
                        dict(spans=True, shape=dict(d_ff=32, n_heads=4, n_kv_heads=1))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build(PLAIN, **options)

    def test_illegal_commands(self):
        load = Instr('DMA_LOAD', 'x', dict(address=0, local=0, words=200))
        pass_ = dict(address=0, activation=0, output=300, rows=8, columns=32, step=100, tokens=3)
        split = dict(op='scaled_highlow', source=0, output=300, count=64, auxiliary=400, extra=310, table=401)
        for bad in ([Instr('LANE_MODE', 'm', dict(mode=7))],
                    [Instr('LANE_MODE', 'm', dict(mode=LANE_MODES['twin'])), Instr('STREAM_GEMV_Q16', 'w', pass_)],
                    [Instr('STREAM_GEMV_Q16', 'w', dict(pass_, merge=True))],
                    [Instr('VECTOR_OP', 'v', split)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                emit_hardware_v1([load, *bad], lanes=16, matrix_columns=8, local_words=1024, head_dim=32,
                                 stream_bytes=1024, stream_tokens=4)


if __name__ == '__main__':
    unittest.main()

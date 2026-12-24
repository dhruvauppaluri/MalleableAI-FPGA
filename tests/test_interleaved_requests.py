"""Several requests in one program: a change of request only moves the KV cache."""
from collections import Counter
import unittest

from compiler.fabric import FabricConfig
from compiler.scaled_decoder import compile_scaled_decoder
from tests.test_fabric_decode import _spec, synthetic_weights

CONFIG = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
SPEC = _spec(n_layers=2, d_model=16, d_ff=32, n_heads=4, n_kv_heads=2, head_dim=8, vocab=32, seq=16)
WEIGHTS = synthetic_weights(SPEC)


def build(prompt, decode, **options):
    return compile_scaled_decoder(SPEC, WEIGHTS, prompt, decode, CONFIG, stream_bytes=1024, seq_engine=True,
                                  telemetry=True, **options)


class InterleavedTests(unittest.TestCase):
    def test_one_request_is_the_ordinary_program(self):
        plain = build([1, 7, 13], 2)
        turned = build([[1, 7, 13]], [2], turns=[[(0, 2)], [(0, 1)], [(0, 1)], [(0, 1)]])
        self.assertEqual(plain.commands, turned.commands)
        self.assertEqual(tuple(plain.memory), tuple(turned.memory))

    def test_a_switch_moves_only_the_cache(self):
        turns = [[(0, 2)], [(1, 1)], [(1, 1)], [(0, 1)], [(0, 1)]]
        opcodes = Counter(c & 255 for c in build([[1, 7], [5]], [2, 1], turns=turns).commands)
        # Five descriptors per layer at the start, then two per layer and switch.
        self.assertEqual(opcodes[16], SPEC['n_layers'] * (5 + 2 * 2))
        self.assertEqual(opcodes[5], len(turns))

    def test_two_requests_share_the_weight_passes(self):
        def matrices(turns):
            return Counter(c & 255 for c in build([[1], [5]], [1, 1], turns=turns).commands)[15]
        self.assertLess(matrices([[(0, 1), (1, 1)]] * 2), matrices([[(0, 1)], [(1, 1)]] * 2))

    def test_a_guess_runs_two_positions(self):
        turns = [[(0, 2)], [(0, 1, 9)], [(0, 2, 4)]]            # one wrong guess, one right
        guessed = build([[1, 7]], [3], turns=turns)
        plain = build([[1, 7]], [3], turns=[[(0, 2)], [(0, 1)], [(0, 1)], [(0, 1)]])
        self.assertEqual(set(guessed.observations), set(plain.observations))
        self.assertEqual(Counter(c & 255 for c in guessed.commands)[5], 3)

    def test_illegal_guesses(self):
        for turns in ([[(0, 2, 9)], [(0, 1)], [(0, 1)], [(0, 1)]],                 # a prompt position
                      [[(0, 2)], [(0, 1)], [(0, 1)], [(0, 1, 9)]],                 # past the end
                      [[(0, 2)], [(0, 2, 32)], [(0, 1)]], [[(0, 2)], [(0, 3, 4)]]):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                build([[1, 7]], [3], turns=turns)

    def test_illegal_turns(self):
        rest = [[(0, 1)], [(0, 1)]]
        for turns in ([[(0, 2)]], [[(0, 2)], [(0, 2)], [(1, 1)], [(1, 1)]], [[(2, 1)]], [[(0, 0)]], [[(0, 3)]], [[]],
                      [[(0, 2)], [(1, 2)], *rest], [[(0, 1), (0, 1)], [(1, 1)], [(1, 1)], *rest],
                      [[(0, 2), (1, 1)], [(1, 1)], *rest]):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                build([[1, 7], [5]], [2, 1], turns=turns)


if __name__ == '__main__':
    unittest.main()

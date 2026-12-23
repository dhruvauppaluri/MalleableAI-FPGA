"""The two-stage output head (ADR-0024): order, rule, memory layout, encoding and compiled programs."""
import unittest

import numpy as np

from compiler.codegen import emit_hardware_v1
from compiler.isa import Instr
from compiler.scaled_decoder import compile_scaled_decoder
from compiler.scaled_integer import ScaledIntegerDecoder, scaled_rows
from compiler.two_stage_head import GROUP, head_image, pick, quick_head, short_list, spread_order
from optimizer.serving.head_study import check, fit
from tests.test_live_guesses import CONFIG, workload


class TwoStageHeadTests(unittest.TestCase):
    def test_a_group_is_spread_over_the_vocabulary(self):
        order = spread_order(640)
        self.assertEqual(sorted(order), list(range(640)))
        self.assertEqual(order[:3].tolist(), [0, 10, 20])
        for bad in (0, 100, 64 * 4096):
            with self.assertRaises(ValueError):
                spread_order(bad)

    def test_the_short_list(self):
        random = np.random.default_rng(0)
        for low in (-1000, 0):
            scores = random.integers(low, 1000, 64 * 9) if low == 0 else random.integers(-1000, -1, 64 * 9)
            wanted, peak = [], None
            for group in range(9):
                part = scores[64 * group:64 * group + 64].tolist()
                best = sorted(range(64), key=lambda i: (-part[i], i))[:2]
                peak = part[best[0]] if peak is None else max(peak, part[best[0]])
                wanted += [64 * group + i for i in best if 4 * part[i] >= peak or part[i] == peak]
            self.assertEqual(short_list(scores).tolist(), wanted)
            values = random.integers(0, 5, len(scores))
            self.assertEqual(pick(scores, values), max(wanted, key=lambda p: (values[p], -wanted.index(p))))

    def test_memory(self):
        random = np.random.default_rng(1)
        rows, scales = scaled_rows(random.normal(size=(128, 60)))
        quick, transform = quick_head(random.normal(size=(128, 60)), random.normal(size=(60, 256)))
        self.assertEqual(transform.shape, (256, 60))
        order = spread_order(128)
        image = head_image(quick, rows, scales, order).view(np.uint8).reshape(-1, 1024)
        self.assertEqual(len(image), 144 * 128 // GROUP)
        for position in (0, 5, 127):
            token = order[position]
            np.testing.assert_array_equal(image[position // 4].reshape(4, 256)[position % 4].view(np.int8), quick[token])
            self.assertEqual(int(image[32 + 2 * position, :4].view('<u4')[0]), scales[token])
            np.testing.assert_array_equal(image[33 + 2 * position, :60].view(np.int8), rows[token])
            self.assertFalse(image[33 + 2 * position, 60:].any())

    def test_encoding(self):
        ready = Instr('DMA_LOAD', 'inputs', dict(address=0, local=0, words=700))
        good = dict(address=1 << 20, activation=0, output=700, rows=2374, columns=512, step=640, tokens=2, pick=True)

        def encode(**changes):
            return emit_hardware_v1([ready, Instr('STREAM_GEMV_Q16', 'head', {**good, **changes})], stream_bytes=1024, stream_tokens=4,
                                    local_words=65536)[1]
        word = encode()
        self.assertEqual(word >> 16 & 0xffffffff, 1 << 20 | 1 << 4 | 1)
        self.assertEqual([word >> at & 0xffff for at in (48, 64, 80, 96, 112)], [0, 700, 2374, 512, 640])
        for bad in (dict(address=1 << 20 | 1024), dict(rows=4096), dict(tokens=3), dict(output=600), dict(columns=680), dict(merge=True)):
            with self.assertRaises(ValueError):
                encode(**bad)

    def test_programs(self):
        prompt = (1, 7, 11, 3)
        spec, weights, guesser = workload(prompt, vocab=640, two_stage=True)
        options = dict(stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=4, sides=2, batched=True, guesser=guesser)
        program = compile_scaled_decoder(spec, weights, list(prompt), 6, CONFIG, **options)
        # Only the last prompt pair picks tokens, and every step picks two.
        picks = lambda part: sum(c & 255 == 15 and c >> 16 & 16 != 0 for c in part)
        self.assertEqual(picks(program.commands), 1)
        self.assertEqual([picks(part) for part in program.live.steps.values()], [1] * 5)
        for changes in (dict(sides=1, guesser=None), dict(batched=False, guesser=None), dict(capture_logits=True, guesser=None)):
            with self.assertRaises(ValueError):
                compile_scaled_decoder(spec, weights, list(prompt), 6, CONFIG, **{**options, **changes})

    def test_the_study_follows_the_reference(self):
        spec, weights, _ = workload((1, 7), vocab=640, two_stage=True)
        model, states, tokens = ScaledIntegerDecoder(spec, weights), [], []
        for token in np.random.default_rng(4).integers(640, size=40).tolist():
            model.step(token)
            states.append(model.trace['model.norm.weight'])
            tokens.append(model.token)
        picked, whole, listed = check(np.asarray(weights['model.embed_tokens.weight']), spec['head_basis'], np.array(states))
        self.assertEqual(picked.tolist(), tokens)
        self.assertTrue(np.any(picked != whole))
        self.assertTrue(np.all(listed >= 1))
        self.assertEqual(fit([np.eye(300)]).shape, (300, 256))


if __name__ == '__main__':
    unittest.main()

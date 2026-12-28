"""Copies from a memory kept between requests (compiler/copied_guess.py KeptCopies, CopyMemory)."""
import random
import unittest

from compiler.copied_guess import KEPT_DECAY, KEPT_LONGEST, KEPT_NEEDED, CopiedGuess, CopyMemory, KeptCopies
from tests.test_live_guesses import CASES, expected_three, workload


class Proven:
    """Reference, as the class Proven of docs/v2/workload-guessers/live/both.py, with a plain dict as memory."""
    def __init__(self, text, memory, needed):
        self.own = CopiedGuess(text)
        self.all = CopiedGuess(text, memory=memory, longest=KEPT_LONGEST)
        self.needed, self.trust = needed, 0.0

    def add(self, token):
        guess = self.all.find()
        if guess is not None:
            self.trust = 0.9 * self.trust + 0.1 * (guess == token)
        self.own.add(token)
        self.all.add(token)

    def find(self, *then):
        return (self.all if self.trust > self.needed else self.own).find(*then)

    def score(self, network_right, copy_right):
        self.own.score(network_right, copy_right)

    better = property(lambda self: self.own.better)


def primed(prompt, answer):
    """A memory taught by one request: the prompt and its answer through a CopiedGuess."""
    memory = CopyMemory()
    copied = CopiedGuess(prompt, memory=memory, longest=KEPT_LONGEST)
    for token in answer:
        copied.add(token)
    return memory


class CopyMemoryTests(unittest.TestCase):
    def test_bounded_and_keeps_recent(self):
        memory = CopyMemory(limit=10)
        for i in range(100):
            memory[(i,)] = i
            self.assertLessEqual(len(memory), 10)
        for i in range(95, 100):
            self.assertEqual(memory.get((i,)), i)
        self.assertIsNone(memory.get((0,)))

    def test_token_zero_is_a_value(self):
        memory = CopyMemory()
        memory[(1, 2)] = 0
        self.assertEqual(memory.get((1, 2)), 0)
        self.assertIsNone(memory.get((2, 1)))

    def test_clear_and_len(self):
        memory = CopyMemory(limit=4)
        for i in range(3):
            memory[(i,)] = i
        self.assertEqual(len(memory), 3)
        memory.clear()
        self.assertEqual(len(memory), 0)
        self.assertIsNone(memory.get((0,)))

    def test_limit_check(self):
        with self.assertRaises(ValueError):
            CopyMemory(limit=1)
        CopyMemory(limit=2)


class KeptCopiesTests(unittest.TestCase):
    def test_empty_memory_is_copied_guess_while_untrusted(self):
        draw = random.Random(7)
        compared = 0
        for _ in range(30):
            prompt = [draw.randrange(4) for _ in range(draw.randrange(1, 8))]
            kept, plain = KeptCopies(prompt, CopyMemory()), CopiedGuess(prompt)
            for _ in range(120):
                if kept.trust > KEPT_NEEDED:
                    break
                self.assertEqual(kept.find(), plain.find())
                self.assertEqual(kept.find(1), plain.find(1))
                compared += 1
                token = draw.randrange(4)
                kept.add(token)
                plain.add(token)
        self.assertGreater(compared, 100)

    def test_second_request_uses_memory_after_twelve_right(self):
        out = list(range(10, 40))                  # distinct tokens, so every suffix says what follows
        memory = primed([1, 2, 3], out)
        kept, plain, streak = KeptCopies([50, 51, 52], memory), CopiedGuess([50, 51, 52]), 0
        for i, token in enumerate(out):
            if kept.trust > KEPT_NEEDED:
                break
            self.assertIsNone(kept.find())
            self.assertIsNone(plain.find())
            streak += kept.kept.find() == token
            kept.add(token)
            plain.add(token)
        self.assertEqual(streak, 12)
        self.assertGreater(kept.trust, KEPT_NEEDED)
        self.assertEqual(kept.find(), out[i])
        self.assertIsNone(plain.find())

    def test_stops_when_memory_is_wrong(self):
        out = list(range(10, 40))
        memory = primed([1, 2, 3], out)
        kept, plain = KeptCopies([50, 51, 52], memory), CopiedGuess([50, 51, 52])
        for token in out[:20]:
            kept.add(token)
            plain.add(token)
        self.assertGreater(kept.trust, KEPT_NEEDED)
        self.assertEqual(kept.find(), out[20])
        self.assertNotEqual(kept.find(), plain.find())
        for wrong in (77, 78, 79, 80):             # after 10 and 11 the memory names the last wrong token, never the one that comes
            for token in (10, 11, wrong):
                kept.add(token)
                plain.add(token)
        self.assertLessEqual(kept.trust, KEPT_NEEDED)
        self.assertEqual(kept.find(), plain.find())

    def test_trust_starts_at_zero_and_users_do_not_share(self):
        out = list(range(10, 40))
        memory = primed([1, 2, 3], out)
        other = primed([1, 2, 3], [])
        kept = KeptCopies([50, 51, 52], memory)
        for token in out[:20]:
            kept.add(token)
        self.assertGreater(kept.trust, KEPT_NEEDED)
        self.assertEqual(KeptCopies([50, 51, 52], memory).trust, 0.0)
        strange = KeptCopies([50, 51, 52], other)
        for token in out[:5]:
            self.assertIsNone(strange.kept.find())
            strange.add(token)
        self.assertEqual(strange.trust, 0.0)

    def test_matches_reference_on_random_streams(self):
        draw = random.Random(5)
        for needed in (0.0, KEPT_NEEDED):
            for _ in range(20):
                prompt = [draw.randrange(6) for _ in range(draw.randrange(1, 12))]
                history = {}
                for _ in range(draw.randrange(0, 3)):      # shared history, copied for each side
                    taught = CopiedGuess(prompt, memory=history, longest=KEPT_LONGEST)
                    for _ in range(40):
                        taught.add(draw.randrange(6))
                mine, reference = KeptCopies(prompt, dict(history), needed=needed), Proven(prompt, dict(history), needed)
                for _ in range(150):
                    self.assertEqual(mine.trust, reference.trust)
                    self.assertEqual(mine.find(), reference.find())
                    self.assertEqual(mine.find(1, 2), reference.find(1, 2))
                    self.assertEqual(mine.better, reference.better)
                    network, copy = draw.random() < 0.5, draw.random() < 0.5
                    mine.score(network, copy)
                    reference.score(network, copy)
                    token = draw.randrange(6)
                    mine.add(token)
                    reference.add(token)
                self.assertEqual(mine.trust, reference.trust)


class ExactnessTests(unittest.TestCase):
    def test_text_is_plain_decoding_with_kept_copies(self):
        for prompt, tokens, words, kv_heads in CASES[:2]:
            spec, weights, guesser = workload(prompt, tokens + 3, words, kv_heads, three=True)
            plain, _, _, _ = expected_three(spec, weights, guesser, prompt, tokens)
            memory = primed(prompt, plain)
            for needed in (0.0, KEPT_NEEDED):
                with self.subTest(prompt=prompt, needed=needed):
                    text, kinds, _, _ = expected_three(spec, weights, guesser, prompt, tokens, KeptCopies(prompt, memory, needed=needed))
                    self.assertEqual(text, plain)
                    self.assertEqual(sum(kept for _, kept, *_ in kinds), kinds[-1][0] + kinds[-1][1] - len(prompt))


if __name__ == '__main__':
    unittest.main()

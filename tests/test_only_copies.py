"""Copied guesses without a network: a chain of copies where there is one, and a token that never fits elsewhere."""
import unittest

from compiler.copied_guess import OnlyCopies, outcome, plan


def step(copied):
    return plan(copied, [7, 8, 9], 0, 0, 1, 10**9, 2)


class OnlyCopiesTest(unittest.TestCase):
    def test_nothing_to_copy(self):
        kind, _, _, second, third = step(OnlyCopies([1, 2, 3, 4], 99))
        self.assertEqual((kind, second, third), ('chain', 99, 99))
        self.assertEqual(outcome(kind, (5, 6), second, third), (1, 0))

    def test_a_copy_and_the_one_after_it(self):
        copied = OnlyCopies([1, 2, 3, 4, 5, 1], 99)
        copied.score(True, False)                  # a network that does better does not matter
        copied.add(2)
        self.assertEqual(step(copied), ('chain', 'copy', 'copy2', 3, 4))

    def test_a_copy_at_the_end_of_the_text(self):
        copied = OnlyCopies([1, 2, 1, 2], 99)
        self.assertEqual(copied.find(), 1)
        self.assertEqual(step(copied)[3:], (1, 2))


if __name__ == '__main__':
    unittest.main()

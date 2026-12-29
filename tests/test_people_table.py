"""Rates and intervals of a people run."""
import unittest

from tools.f2.people_table import CLOCK_HZ, gain, medians, rate


def row(arm, person, cycles, made=100, turn=0, repeat=0):
    return dict(arm=arm, person=person, chat=0, turn=turn, repeat=repeat, made=made, steps=50, cycles=cycles)


class Table(unittest.TestCase):
    def test_median_run_of_each_turn(self):
        rows = [row('full', 'a', c, repeat=i) for i, c in enumerate((900, 100, 200))] + [row('full', 'a', 70, turn=1)]
        self.assertEqual([r['cycles'] for r in medians(rows)['full']['a']], [200, 70])

    def test_rate_is_tokens_over_time(self):
        self.assertEqual(rate([row('x', 'a', CLOCK_HZ), row('x', 'a', 3 * CLOCK_HZ)]), 50)

    def test_gain_pairs_the_people(self):
        one = {p: [row('x', p, c)] for p, c in (('a', 100), ('b', 1000), ('c', 5000))}
        other = {p: [row('y', p, 2 * r[0]['cycles'])] for p, r in one.items()}
        for value in gain(one, other, ['a', 'b', 'c'], draws=200):
            self.assertAlmostEqual(value, 2)

    def test_interval_holds_the_value(self):
        one = {str(i): [row('x', str(i), 1000 + 37 * i)] for i in range(12)}
        other = {str(i): [row('y', str(i), 1500 - 20 * i)] for i in range(12)}
        value, low, high = gain(one, other, sorted(one), draws=500)
        self.assertTrue(low < value < high)


if __name__ == '__main__':
    unittest.main()

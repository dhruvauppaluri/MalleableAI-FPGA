"""The exhaustive check of the driver's bookkeeping passes, and it finds bugs that are put into the driver."""
import contextlib
import inspect
import io
import textwrap
import unittest
from unittest import mock

import compiler.f2_card as f2_card
import compiler.resident as resident
from sim import bookkeeping_check
from sim.resident_check import build


def changed(cls, name, old, new, module):
    """The method with one piece of its source replaced."""
    source = textwrap.dedent(inspect.getsource(getattr(cls, name)))
    assert source.count(old) == 1, old
    space = dict(vars(module))
    exec(source.replace(old, new), space)
    return space[name]


class BookkeepingCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.program = build(0)[5]

    def check(self):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            bookkeeping_check.main(self.program, 2, 3, 2, 2)
        return said.getvalue()

    def test_every_token_is_right(self):
        self.assertIn('every token right', self.check())

    def test_planted_bugs_are_found(self):
        bugs = ((resident.Resident, 'kept', 'while count in self._loose:', 'while False:', resident, resident.Resident),
                (resident.Resident, 'ask', 'self._loose += [p for p in loose if p <= len(self._held)]', 'pass', resident, resident.Resident),
                (f2_card.Card, '_steps_of_three', "behind = kind == 'fork' and lane == 2", 'behind = False', f2_card, bookkeeping_check.SymbolicCard))
        for cls, name, old, new, module, target in bugs:
            with self.subTest(old), mock.patch.object(target, name, changed(cls, name, old, new, module)), self.assertRaises((SystemExit, AssertionError)):
                self.check()


if __name__ == '__main__':
    unittest.main()

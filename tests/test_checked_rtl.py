import sys
import unittest

from sim.checked_rtl import check_run


class SimulatorStatus(unittest.TestCase):
    def test_success(self):
        self.assertEqual(check_run([sys.executable, '-c', "print('PASS: verified')"]),
                         'PASS: verified\n')

    def test_contradictory_results(self):
        for code in ["print('no checks')", "print('PASS'); exit(1)",
                     "print('PASS'); print('[42] %Fatal: missing fixture')",
                     "import sys; print('ERROR: bus', file=sys.stderr); print('PASS')"]:
            with self.subTest(code=code), self.assertRaises(RuntimeError):
                check_run([sys.executable, '-c', code])

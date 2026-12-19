import sys
import unittest
from unittest.mock import patch

from compiler.decoder import DecoderProgram
from sim.transport import Simulator


class TransportTests(unittest.TestCase):
    program = DecoderProgram((5,), (42,), {'value': (0, 1)}, 1)
    report = 'TOKEN step=0 cycles=8 read_bytes=4\nCOLLECT commands=1 syncs=1 ranges=1\n'

    def test_lifecycle(self):
        with Simulator(sys.executable) as device:
            with self.assertRaises(RuntimeError):
                device.execute()
            with self.assertRaises(RuntimeError):
                device.collect()
            device.load(self.program)
            with self.assertRaises(RuntimeError):
                device.load(self.program)
            self.assertFalse((device._root / 'run.checks').exists())
            self.assertEqual((device._root / 'run.ranges').read_text(), '0000000000000001\n')
        self.assertFalse(device._root.exists())

    def test_invalid_program(self):
        for program in [DecoderProgram((1,), (42,), {}, 1),
                        DecoderProgram((5,), (42,), {'invalid': (0, 2)}, 1),
                        DecoderProgram((5,), (42,), {}, 1, (0,)),
                        DecoderProgram((5,), (42,), {}, 1, (0, 1))]:
            with Simulator(sys.executable) as device, self.assertRaises(ValueError):
                device.load(program)

    def test_poll_and_collect(self):
        with patch('sim.transport.subprocess.Popen') as process, Simulator(sys.executable) as device:
            device.load(self.program)
            device.execute()
            process.return_value.poll.return_value = None
            self.assertFalse(device.poll())
            with self.assertRaises(RuntimeError):
                device.collect()
            (device._root / 'log').write_text(self.report)
            process.return_value.poll.return_value = 0
            self.assertTrue(device.poll())
            for data in ('', '0000xxxx\n', '00000001\n00000000\n'):
                (device._root / 'output').write_text(data)
                with self.assertRaises(ValueError):
                    device.collect()
            (device._root / 'output').write_text('0000002a\n')
            self.assertEqual(device.collect().observations, {'value': (42,)})

    def test_fail_closed(self):
        for code, report in [(1, self.report), (0, self.report + 'FATAL: late fault\n'),
                             (0, self.report * 2), (0, self.report.replace('step=0', 'step=1')),
                             (0, self.report.replace('ranges=1', 'ranges=2')), (0, '')]:
            with patch('sim.transport.subprocess.Popen') as process, Simulator(sys.executable) as device:
                device.load(self.program)
                device.execute()
                process.return_value.poll.return_value = code
                (device._root / 'log').write_text(report)
                with self.assertRaises(RuntimeError):
                    device.poll()
                with self.assertRaises(RuntimeError):
                    device.collect()

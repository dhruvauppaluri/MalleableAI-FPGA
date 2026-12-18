import unittest
from dataclasses import replace
from compiler.codegen import emit_hardware_v1
from compiler.isa import Instr
from compiler.state_slots import StateSlot


class SlotCommands(unittest.TestCase):
    def test_snapshot_encoding(self):
        a = StateSlot(2, 0, 24, 128)
        b = StateSlot(3, 256, 24, 128)
        direct, = emit_hardware_v1(a.snapshot(b), head_dim=8)
        self.assertEqual(direct & 255, 28)
        self.assertEqual(direct >> 16, 2 | 3 << 16)
        program = emit_hardware_v1(a.configure() + b.configure() + a.snapshot(b, 19), head_dim=8)
        self.assertEqual([w & 255 for w in program[-3:]], [20, 21, 22])
        self.assertEqual(program[-3] >> 16, 2 | 19 << 8 | 24 << 24)
        self.assertEqual(program[-2] >> 16, 3 | 19 << 8 | 24 << 24)
        self.assertEqual(program[-1] >> 16, 3)
        with self.assertRaises(ValueError):
            emit_hardware_v1([a.transfer('SEQ_WRITE', 0)])
        with self.assertRaises(ValueError):
            emit_hardware_v1([Instr('SEQ_ROLLBACK', 'bad', dict(layer=2, words=24))])

    def test_geometry(self):
        a = StateSlot(2, 0, 24, 128)
        for change in (dict(base=1), dict(layer=32), dict(words=0), dict(words=11),
                       dict(stride=64), dict(base=2**34-128), dict(layer=False)):
            with self.assertRaises(ValueError):
                replace(a, **change).configure()
        for b in (a, StateSlot(3, 128, 24, 128), StateSlot(3, 256, 8, 128)):
            with self.assertRaises(ValueError):
                a.snapshot(b, 0)
        with self.assertRaises(ValueError):
            a.snapshot(StateSlot(3, 256, 24, 128), 65535)

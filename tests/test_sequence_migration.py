from dataclasses import replace
import unittest

from compiler.codegen import emit_hardware_v1
from compiler.sequence_migration import KVLayer, SequenceImage


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.layers = (KVLayer(0, 2, 8, 96), KVLayer(1, 2, 8, 45, 64),
                       KVLayer(2, 2, 8, 6, 8))
        self.image = SequenceImage(64 << 30, 65, self.layers)

    def test_round_trip_fields(self):
        image = self.image
        self.assertEqual(image.blocks, 3)
        self.assertEqual(image.end - image.base, (65 + 64 + 8) * 128)
        for seq, ops in [(1, image.spill(1)), (4, image.restore(4, layers=self.layers))]:
            words = emit_hardware_v1(ops, head_dim=8)
            self.assertEqual([w >> 56 for w in words],
                             [image.base + i * 128 for i in (0, 65, 129)])
            self.assertEqual([(w >> 24) & 255 for w in words], [seq] * 3)

    def test_allocation_boundaries(self):
        size = self.image.end - self.image.base
        end = 80 << 30
        self.assertEqual(replace(self.image, base=end - size).end, end)
        for bad in [dict(base=end-size+32), dict(base=1 << 32), dict(base=(64 << 30)+4),
                    dict(positions=True), dict(positions=97), dict(layers=()),
                    dict(layers=self.layers * 2), dict(beat=64),
                    dict(layers=(replace(self.layers[1], ring=60),))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(self.image, **bad)
        for sid in (True, 0, 5):
            with self.assertRaises(ValueError):
                self.image.spill(sid)
        with self.assertRaises(ValueError):
            self.image.restore(1, layers=self.layers[::-1])
        with self.assertRaises(ValueError):
            self.image.restore(1, layers=self.layers, beat=64)

    def test_qwen_layout(self):
        layers = tuple(KVLayer(i, 8, 128, 4096) for i in range(28))
        image = SequenceImage(16 << 30, 4096, layers, 128)
        self.assertEqual(image.end - image.base, 896 << 20)
        self.assertEqual(image.blocks, 128)
        self.assertEqual(len(image.restore(2, layers=layers, beat=128)), 28)

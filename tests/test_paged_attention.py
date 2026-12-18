import unittest

from compiler.codegen import emit_hardware_v1
from compiler.fabric import FabricConfig
from compiler.isa import Instr
from compiler.scaled_decoder import compile_scaled_decoder
from tests.test_fabric_decode import _spec, synthetic_weights


class PagedAttentionTests(unittest.TestCase):
    def compile(self, pages, **kwargs):
        spec = _spec(seq_block_order=pages, seq=70, **kwargs)
        config = FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv')
        return compile_scaled_decoder(spec, synthetic_weights(spec), [1] * 32, 2, config,
                                      stream_bytes=32, seq_engine=True)

    def test_physical_stride_and_lifetime(self):
        program = self.compile([4, 1])
        words = program.commands
        controls = [(w & 255, w >> 16) for w in words if 25 <= w & 255 <= 27]
        self.assertEqual(controls, [(25, 4), (25, 1), (26, 513), (27, 1)])
        appends = [w for w in words if w & 255 == 18]
        attends = [w for w in words if w & 255 == 17]
        self.assertEqual((len(appends), len(attends)), (34, 34))
        self.assertTrue(all(w >> 80 == 1 for w in appends))
        self.assertTrue(all((w >> 104) & 255 == 1 for w in attends))
        self.assertEqual(program.observations['cache0.keys'][1], 5 * 32 * 4)
        self.assertEqual(words[-2] & 255, 27)
        self.assertEqual(words[-1] & 255, 5)

    def test_reject_invalid_pools(self):
        for pages in ([], [0], [1, 1], [0, 128], [-1, 1], [1, False], [1, 1.0], 2):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                self.compile(pages)

    def test_paged_hints(self):
        program = self.compile([1, 0], seq_prefetch=True, n_layers=2)
        hints = [w for w in program.commands if w & 255 == 24]
        self.assertTrue(hints)
        self.assertTrue(all(w >> 32 == 1 for w in hints))

    def test_control_fields(self):
        for op, args in [('SEQ_SEED', dict(block=65536)), ('SEQ_CLOSE', dict(sequence=0)),
                         ('SEQ_OPEN', dict(sequence=1, blocks=0)),
                         ('SEQ_OPEN', dict(sequence=0, blocks=1)),
                         ('SEQ_CLOSE', dict(sequence=1, blocks=1))]:
            with self.subTest(op=op, args=args), self.assertRaises(ValueError):
                emit_hardware_v1([Instr(op, 'invalid', args)])

    def test_speculative_fields(self):
        for op, code in [('SEQ_COMMIT', 22), ('SEQ_ROLLBACK', 23)]:
            word = emit_hardware_v1([Instr(op, 'resolve', dict(layer=2, sequence=3))])[0]
            self.assertEqual(word >> 16, 0x302)
            self.assertEqual(word & 255, code)
        for sequence, speculative in [(0, 1), (1, 2)]:
            args = dict(layer=0, position=0, key=0, value=8, words=8,
                        sequence=sequence, speculative=speculative)
            with self.assertRaisesRegex(ValueError, 'speculat' if sequence == 0 else 'range'):
                emit_hardware_v1([Instr('SEQ_APPEND', 'draft', args)])

    def test_shared_prefix(self):
        args = dict(layer=5, source=1, sequence=2, positions=44)
        word = emit_hardware_v1([Instr('SEQ_COPY', 'fork', args)])[0]
        self.assertEqual(word >> 16, (44 << 24) | (2 << 16) | (1 << 8) | 5)
        for bad in [dict(source=2), dict(source=0), dict(sequence=0),
                    dict(positions=0), dict(positions=1 << 24)]:
            with self.assertRaises(ValueError):
                emit_hardware_v1([Instr('SEQ_COPY', 'fork', {**args, **bad})])

    def test_migration(self):
        fields = dict(layer=2, sequence=1, positions=65, address=64 << 30)
        for code, op in enumerate(('SEQ_SPILL', 'SEQ_RESTORE'), 29):
            word, = emit_hardware_v1([Instr(op, op, fields)])
            self.assertEqual(word & 255, code)
            self.assertEqual(word >> 16, 2 | 1 << 8 | 65 << 16 | 64 << 70)
            for invalid in [dict(sequence=0), dict(positions=0), dict(address=0),
                            dict(address=(64 << 30) + 4), dict(address=80 << 30)]:
                with self.assertRaises(ValueError):
                    emit_hardware_v1([Instr(op, op, {**fields, **invalid})])

    def test_query_group_limits(self):
        load = Instr('DMA_LOAD', 'inputs', dict(address=0, local=0, words=4161))
        fields = dict(layer=0, head=0, query=4097, output=4161, table=0, positions=1, queries=8)

        def emit(**changes):
            return emit_hardware_v1([load, Instr('SEQ_ATTEND', 'group', fields | changes)],
                                    head_dim=8, local_words=4225)[-1]

        self.assertEqual(emit() >> 112, 7)
        for bad in (dict(queries=0), dict(queries=9), dict(queries=True), dict(pair=1),
                    dict(query=4098), dict(output=4160), dict(output=4162)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                emit(**bad)

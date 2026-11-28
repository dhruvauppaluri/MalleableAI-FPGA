import unittest
from compiler.architecture_comparison import eight_rows
from compiler.fusion_report import compare_fusion
from compiler.tape_metrics import bytes_per_token_table
from compiler.tape_overlap import project_model
from compiler.frontend import from_transformer_spec
from compiler.scheduling import compile_model
from compiler.cost_model import estimate
from compiler.fabric import FabricConfig
from pathlib import Path
from optimizer.advanced import speculative_justified
from optimizer.tape_fit import fit_tape
from optimizer.runtime import lut_policy, select_config
from verification.integer_ops import int4_unpack
from malleable.llm.records import PERSONALITIES


def spec(**kw):
    row = dict(family='llama', n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
               head_dim=16, d_ff=128, vocab=256, seq=128, batch=1, phase='prefill')
    row.update(kw)
    return row


class PlanCompletionTests(unittest.TestCase):
    def test_phase2_metrics_from_frozen_tapes(self):
        table = bytes_per_token_table()
        q3 = {r['index']: r for r in table['qwen3']['runs']}
        self.assertGreater(q3[0]['bytes_per_token'], 0)
        self.assertGreater(q3[8]['cycles'] / q3[1]['cycles'], 1.5)
        self.assertGreater(q3[0]['mean_dram_bound_fraction'], 0.5)
        self.assertIn('not board DRAM', q3[0]['provenance'])

    def test_phase4_decode_marks_kv_append(self):
        graph = from_transformer_spec(spec(phase='decode', seq=256))
        cfg = FabricConfig(exec_mode='gemv', active_columns=2, active_lanes=8)
        schedule = compile_model(graph, cfg)
        writes = [i for i in schedule if i.op == 'CACHE_WRITE']
        self.assertTrue(writes)
        self.assertTrue(all(i.meta.get('kv_append') for i in writes))
        reads = [i for i in schedule if i.op == 'CACHE_READ']
        self.assertTrue(all(i.meta.get('kv') for i in reads))

    def test_phase5_int4_unpack_is_sign_extended(self):
        self.assertEqual(int4_unpack(0x1A), (-6, 1))
        self.assertEqual(int4_unpack(0x8F), (-1, -8))

    def test_phase6_fusion_keeps_legal_schedule(self):
        report = compare_fusion(spec())
        self.assertTrue(report['has_qkv_rope'])
        self.assertTrue(report['has_residual_norm'])
        self.assertTrue(report['has_swiglu_silu'])
        self.assertIn('not Fmax', report['provenance'])

    def test_phase7_tape_labels_change_cost_method(self):
        tape = project_model('qwen3')['runs'][0]
        cfg = FabricConfig()
        schedule = compile_model(from_transformer_spec(spec()), cfg)
        plain = estimate(schedule, cfg)
        labeled = estimate(schedule, cfg, tape=tape)
        self.assertEqual(plain['method'], 'analytical-roofline-v2')
        self.assertEqual(labeled['method'], 'analytical-tape-overlap-v2')
        self.assertGreater(labeled['overlap_cycles'], 0)

    def test_phase8_linear_fit_does_not_replace_lut(self):
        fit = fit_tape('qwen3')
        self.assertTrue(fit['default_remains_lut'])
        self.assertEqual(fit['n'], 10)
        chosen = select_config(spec())
        lut = lut_policy(spec())
        self.assertEqual(
            (chosen['config'].active_columns, chosen['config'].active_lanes),
            (lut.active_columns, lut.active_lanes),
        )

    def test_phase9_speculative_stays_off(self):
        stress = {r['index']: r for r in bytes_per_token_table()['qwen3']['runs']}[8]
        gate = speculative_justified(stress)
        self.assertFalse(gate['enable'])
        self.assertFalse(gate['justified'])

    def test_phase11_eight_rows(self):
        rows = eight_rows('qwen3')
        self.assertEqual(len(rows), 8)
        names = [r['architecture'] for r in rows]
        self.assertEqual(names[0], 'v1-compact-int8')
        self.assertEqual(names[4], 'v1-balanced-axi-stress')
        self.assertEqual(rows[7]['default_scheduler'], 'lut')
        self.assertFalse(rows[7]['speculative_decode'])

    def test_opentpu_removed_and_v1_names_remain(self):
        self.assertFalse((Path(__file__).resolve().parents[1] / 'third_party' / 'opentpu').exists())
        self.assertEqual(
            [p.matrix_columns for p in PERSONALITIES.values()],
            [2, 4, 8, 4],
        )
        self.assertEqual(PERSONALITIES['balanced'].config().numeric_contract, 'malleable-v2-int8-int32')


if __name__ == '__main__':
    unittest.main()

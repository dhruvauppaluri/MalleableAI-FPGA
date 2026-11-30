import random
import unittest

from compiler.frontend import from_transformer_spec
from compiler.scheduling import compile_model
from compiler.passes import fuse_residual_norm
from compiler.fabric import FabricConfig
from compiler.tape_overlap import project_model, REPORTS
from malleable.llm.records import PERSONALITIES, Personality
from verification.integer_ops import lut_softmax_gap, swiglu_i8, silu_i8, sigmoid_q8, SIGMOID_Q8_BINS


def _vec(rng, dim, lo=-8, hi=8):
    return [rng.randint(lo, hi) for _ in range(dim)]


class TapeOverlapTests(unittest.TestCase):
    def test_frozen_reports_exist_and_are_not_rerun(self):
        self.assertTrue(REPORTS['qwen3'].is_file())
        self.assertTrue(REPORTS['qwen35'].is_file())

    def test_pingpong_projection_from_axi_beats(self):
        qwen3 = project_model('qwen3')
        by_index = {r['model_run_index']: r for r in qwen3['runs']}
        compact = by_index[0]
        stress = by_index[8]
        self.assertEqual(compact['personality'], 'compact')
        self.assertEqual(stress['workload'], 'axi-stress')
        self.assertGreater(stress['observed_cycles'], compact['observed_cycles'])
        for row in (compact, stress):
            ping = row['residual_model']
            self.assertLess(ping['pingpong_cycles'], ping['serial_cycles'])
            self.assertGreater(ping['overlap_cycles'], 0)
            self.assertIn('not a new RTL tape', row['provenance'])
            self.assertIn('not physical DRAM', row['provenance'])
        # Extra MXU columns do not erase the AXI-stress hit on the frozen tape.
        self.assertGreater(
            stress['observed_cycles'] / by_index[1]['observed_cycles'], 1.5
        )
        # Hide-compute-behind-fill is larger when fill >> compute (stress).
        self.assertGreater(
            stress['residual_model']['model_save_fraction'],
            compact['dram_bound_model']['model_save_fraction'] * 0.2,
        )


class LutSoftmaxGapTests(unittest.TestCase):
    def test_dim64_long_context_reports_gap(self):
        rng = random.Random(20261128)
        rows = []
        for seq in (64, 128, 256):
            q = _vec(rng, 64)
            keys = [_vec(rng, 64) for _ in range(seq)]
            values = [_vec(rng, 64) for _ in range(seq)]
            causal = [i <= seq // 2 for i in range(seq)]
            gap = lut_softmax_gap(q, keys, values, causal)
            self.assertEqual(gap['dim'], 64)
            self.assertEqual(gap['seq'], seq)
            self.assertEqual(len(gap['lut']), 64)
            rows.append(gap)
        # Scaled logits put mass inside the LUT's 16-count window; do not treat
        # a raw-dot argmax collapse as "LUT equals IEEE softmax".
        self.assertTrue(any(not r['exact_i8_match_scaled'] for r in rows))
        self.assertGreater(max(r['max_abs_i8_scaled'] for r in rows), 0)

    def test_swiglu_matches_lut_bins(self):
        self.assertEqual(len(SIGMOID_Q8_BINS), 16)
        self.assertEqual(sigmoid_q8(-128), 6)
        self.assertEqual(sigmoid_q8(127), 250)
        self.assertEqual(swiglu_i8(20, -3), (silu_i8(20) * -3) >> 8)


class FabricIdentityTests(unittest.TestCase):
    def test_opentpu_tree_is_gone(self):
        from pathlib import Path
        self.assertFalse((Path(__file__).resolve().parents[1] / 'third_party' / 'opentpu').exists())

    def test_personality_config_is_fabric(self):
        cfg = PERSONALITIES['compact'].config(context=128)
        self.assertEqual(cfg.MCOLS, 2)
        self.assertEqual(cfg.active_columns, 2)
        self.assertEqual(cfg.numeric_contract, 'malleable-v2-int8-int32')

    def test_personality_config_sizes_unchanged(self):
        self.assertEqual(
            [(p.name, p.matrix_columns, p.vector_lanes, p.fifo_depth)
             for p in PERSONALITIES.values()],
            [('compact', 2, 8, 128), ('balanced', 4, 8, 512),
             ('compute', 8, 16, 512), ('buffered', 4, 8, 1024)],
        )
        self.assertTrue(hasattr(Personality, 'config'))


class FusionTests(unittest.TestCase):
    def test_residual_norm_fusion(self):
        spec = dict(family='llama', n_layers=1, d_model=64, n_heads=4, n_kv_heads=2,
                    head_dim=16, d_ff=128, vocab=32, seq=32, batch=1, phase='prefill')
        cfg = FabricConfig()
        with self.assertRaisesRegex(ValueError, 'invalid n_kv_heads'):
            from_transformer_spec(dict(spec, n_kv_heads=0))
        graph = from_transformer_spec(spec)
        fused_graph = fuse_residual_norm(graph)
        available = {'tokens', 'kv'}
        for node in fused_graph.nodes:
            self.assertTrue(set(node.inputs) <= available, node.name)
            available.update(node.outputs)
        fused = compile_model(graph, cfg, fuse=True)
        self.assertTrue(any('+rms_norm' in i.target for i in fused))
        self.assertTrue(any('+rope' in i.target for i in fused))


if __name__ == '__main__':
    unittest.main()

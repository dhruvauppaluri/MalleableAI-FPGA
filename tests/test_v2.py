import unittest
from compiler.fabric import (FabricConfig, UNIFIED_FABRIC, legal_config, profile,
                             PROFILES, kind7_word)
from compiler.frontend import from_transformer_spec
from compiler.scheduling import compile_model
from compiler.cost_model import estimate
from compiler.codegen import emit
from compiler.cli import compile_spec
from optimizer.runtime import lut_policy, select_config, candidates
from optimizer.features import extract
from optimizer.training import fit_linear, predict_latency
from optimizer.datasets import record
from verification.golden import legality


def spec(family='llama', phase='prefill', seq=128, layers=2, **kw):
    row = dict(family=family, n_layers=layers, d_model=64, n_heads=4, n_kv_heads=2,
               head_dim=16, d_ff=128, vocab=256, seq=seq, batch=1, phase=phase)
    row.update(kw)
    return row


class V2CompilerTests(unittest.TestCase):
    def test_unified_fabric_is_the_compute_envelope(self):
        self.assertEqual(UNIFIED_FABRIC['matrix_columns'], 8)
        self.assertEqual(UNIFIED_FABRIC['vector_lanes'], 16)
        self.assertEqual(tuple(PROFILES), ('compact', 'balanced', 'compute', 'buffered'))
        compact = profile('compact')
        self.assertEqual((compact.active_columns, compact.active_lanes, compact.fifo_depth), (2, 8, 128))
        self.assertTrue(PROFILES['compact']['compile_time'])
        self.assertTrue(legal_config(compact))
        self.assertTrue(legality(FabricConfig()))
        with self.assertRaises(ValueError):
            FabricConfig(active_columns=16)
        with self.assertRaises(ValueError):
            kind7_word(profile('compute'))
        self.assertEqual(kind7_word(FabricConfig(active_columns=1, active_lanes=4, tile_log2=1)), 0x00010104)

    def test_families_are_metadata_not_qwen_rtl(self):
        for family, kv in (('qwen', 4), ('llama', 2), ('gemma', 1), ('mistral', 2)):
            graph = from_transformer_spec(spec(family=family, n_kv_heads=kv, n_heads=4))
            self.assertEqual(graph.family, family)
            ops = {n.op for n in graph.nodes}
            if kv == 1:
                self.assertIn('mqa', ops)
            elif kv < 4:
                self.assertIn('gqa', ops)
            else:
                self.assertIn('attention', ops)
            self.assertIn('swiglu', ops)
            self.assertIn('rope', ops)

    def test_illegal_config_never_reaches_codegen(self):
        graph = from_transformer_spec(spec())
        with self.assertRaises(ValueError):
            compile_model(graph, object())
        cfg = FabricConfig()
        object.__setattr__(cfg, 'active_columns', 99)
        with self.assertRaises(ValueError):
            compile_model(graph, cfg)

    def test_prefetch_schedule_and_analytical_overlap(self):
        graph = from_transformer_spec(spec())
        cfg = FabricConfig()
        fused = compile_model(graph, cfg, prefetch=True, fuse=True)
        plain = compile_model(graph, cfg, prefetch=False, fuse=False)
        self.assertEqual(fused[0].op, 'CONFIG_UPDATE')
        self.assertEqual(fused[-1].op, 'SYNC')
        self.assertIn('PREFETCH', {i.op for i in fused})
        self.assertNotIn('PREFETCH', {i.op for i in plain})
        self.assertTrue(any('+rope' in i.target for i in fused))
        with_pf = estimate(fused, cfg)
        without = estimate(plain, cfg)
        self.assertGreater(with_pf['overlap_cycles'], 0)
        self.assertGreaterEqual(with_pf['memory_cycles'], without['memory_cycles'])
        self.assertEqual(without['overlap_cycles'], 0)
        program = emit(fused, cfg)
        self.assertEqual(program['config'][0][0], 'profile-only')

    def test_decode_emits_gemv_not_gemm(self):
        graph = from_transformer_spec(spec(phase='decode', seq=512))
        cfg = lut_policy(spec(phase='decode', seq=512))
        self.assertEqual(cfg.exec_mode, 'gemv')
        ops = {i.op for i in compile_model(graph, cfg)}
        self.assertIn('GEMV', ops)
        self.assertNotIn('GEMM', ops)
        self.assertIn('ATTENTION', ops)


class V2OptimizerTests(unittest.TestCase):
    def test_lut_matches_rtl_policy(self):
        pre = lut_policy(spec(phase='prefill', seq=128))
        dec = lut_policy(spec(phase='decode', seq=2048))
        self.assertEqual((pre.active_columns, pre.active_lanes, pre.exec_mode), (8, 16, 'gemm'))
        self.assertEqual((dec.active_columns, dec.active_lanes, dec.exec_mode, dec.tile_log2), (2, 8, 'gemv', 3))

    def test_select_config_uses_analytical_default_and_hysteresis(self):
        chosen = select_config(spec(phase='prefill', seq=128))
        self.assertTrue(legal_config(chosen['config']))
        self.assertEqual(chosen['regret'], 0.0)
        current = chosen['config']
        held = select_config(spec(phase='prefill', seq=128), hysteresis=10**9, current=current)
        self.assertTrue(held['kept'])
        self.assertEqual(held['config'], current)

    def test_linear_model_ranks_from_labels_not_invention(self):
        rows = []
        for cols in (2, 4, 8):
            for lanes in (8, 16):
                cfg = FabricConfig(active_columns=cols, active_lanes=lanes)
                s = spec(seq=64 + 32 * cols)
                graph = from_transformer_spec(s)
                schedule = compile_model(graph, cfg)
                latency = estimate(schedule, cfg)['exposed_cycles']
                rows.append({'features': extract(s, cfg), 'latency': latency})
        weights = fit_linear(rows)
        cfg_slow = FabricConfig(active_columns=2, active_lanes=8)
        cfg_fast = FabricConfig(active_columns=8, active_lanes=16)
        s = spec(seq=128)
        pred_slow = predict_latency(weights, extract(s, cfg_slow))
        pred_fast = predict_latency(weights, extract(s, cfg_fast))
        self.assertLess(pred_fast, pred_slow)
        def predictor(feats):
            return predict_latency(weights, feats)
        picked = select_config(s, predictor=predictor)
        self.assertTrue(legal_config(picked['config']))

    def test_dataset_record_is_content_addressed(self):
        cfg = FabricConfig()
        a = record(spec(), cfg, {'axi_latency': 20}, {'exposed_cycles': 10}, 'deadbeef', 0)
        b = record(spec(), cfg, {'axi_latency': 20}, {'exposed_cycles': 10}, 'deadbeef', 0)
        self.assertEqual(a['id'], b['id'])
        self.assertEqual(a['source_commit'], 'deadbeef')

    def test_cli_compiles_without_checkpoints(self):
        out = compile_spec(spec(family='gemma', n_kv_heads=1, n_heads=4))
        self.assertEqual(out['family'], 'gemma')
        self.assertGreater(out['nodes'], 4)
        self.assertEqual(out['cost']['method'], 'analytical-roofline-v2')

    def test_v1_personality_table_still_matches_profiles(self):
        from malleable.llm.records import PERSONALITIES
        self.assertEqual([(p.matrix_columns, p.vector_lanes, p.fifo_depth) for p in PERSONALITIES.values()],
                         [(2, 8, 128), (4, 8, 512), (8, 16, 512), (4, 8, 1024)])
        for name, p in PERSONALITIES.items():
            row = profile(name)
            self.assertEqual(row.active_columns, p.matrix_columns)
            self.assertEqual(row.active_lanes, p.vector_lanes)
            self.assertEqual(row.fifo_depth, p.fifo_depth)


if __name__ == '__main__':
    unittest.main()

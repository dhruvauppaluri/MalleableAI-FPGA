import random
import unittest

from compiler.frontend import from_transformer_spec
from compiler.scheduling import compile_model
from compiler.fabric import profile
from malleable.llm.fabric_execute import FabricEngine, greedy_token
from verification.integer_ops import matvec_i8, round_ties_away, requant_params


def _spec(**kw):
    spec = dict(family='llama', n_layers=1, d_model=8, n_heads=2, n_kv_heads=1,
                head_dim=4, d_ff=16, vocab=12, seq=128, batch=1, phase='decode',
                rope_theta=10000.0, partial_rotary_factor=1.0)
    spec.update(kw)
    return spec


def _rand_mat(rng, rows, cols, scale=0.05):
    return [[rng.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


def _rand_vec(rng, n):
    return [0.8 + rng.uniform(-0.1, 0.1) for _ in range(n)]


def synthetic_weights(spec, seed=3):
    rng = random.Random(seed)
    d, vocab, ff, layers = spec['d_model'], spec['vocab'], spec['d_ff'], spec['n_layers']
    qdim = spec['n_heads'] * spec['head_dim']
    kdim = spec['n_kv_heads'] * spec['head_dim']
    w = {
        'model.embed_tokens.weight': _rand_mat(rng, vocab, d),
        'model.norm.weight': _rand_vec(rng, d),
        'lm_head.weight': _rand_mat(rng, vocab, d),
    }
    for i in range(layers):
        p = f'model.layers.{i}'
        w[p + '.input_layernorm.weight'] = _rand_vec(rng, d)
        w[p + '.post_attention_layernorm.weight'] = _rand_vec(rng, d)
        w[p + '.self_attn.q_proj.weight'] = _rand_mat(rng, qdim, d)
        w[p + '.self_attn.k_proj.weight'] = _rand_mat(rng, kdim, d)
        w[p + '.self_attn.v_proj.weight'] = _rand_mat(rng, kdim, d)
        w[p + '.self_attn.o_proj.weight'] = _rand_mat(rng, d, qdim)
        w[p + '.mlp.gate_proj.weight'] = _rand_mat(rng, ff, d)
        w[p + '.mlp.up_proj.weight'] = _rand_mat(rng, ff, d)
        w[p + '.mlp.down_proj.weight'] = _rand_mat(rng, d, ff)
        if spec.get('qk_norm'):
            w[p + '.self_attn.q_norm.weight'] = _rand_vec(rng, spec['head_dim'])
            w[p + '.self_attn.k_norm.weight'] = _rand_vec(rng, spec['head_dim'])
    return w


class FabricDecodeTests(unittest.TestCase):
    def test_requant_and_matvec_contract(self):
        self.assertEqual(round_ties_away(8, 4), 1)
        self.assertEqual(round_ties_away(-8, 4), -1)
        self.assertEqual(round_ties_away(7, 4), 0)
        w = [[1, 0], [0, 1]]
        self.assertEqual(matvec_i8(w, [3, -2], 1, 0), [3, -2])
        m, s = requant_params([[127] * 4])
        self.assertEqual(m, 1)
        self.assertGreaterEqual(s, 1)

    def test_fractional_checkpoint_weights_survive_packing(self):
        spec = _spec()
        engine = FabricEngine(spec, synthetic_weights(spec))
        self.assertTrue(any(x != 0 for row in engine.pack['embed'] for x in row))
        self.assertTrue(any(x != 0 for row in engine.pack['lm_head']['w'] for x in row))
        self.assertGreater(len(set(engine.step(3))), 1)

    def test_kv_grows_and_greedy_is_deterministic(self):
        spec = _spec()
        weights = synthetic_weights(spec)
        a = FabricEngine(spec, weights)
        b = FabricEngine(spec, weights)
        seq = [1, 2, 3]
        out_a, out_b = [], []
        for t in seq:
            la, lb = a.step(t), b.step(t)
            out_a.append(greedy_token(la, spec['vocab']))
            out_b.append(greedy_token(lb, spec['vocab']))
        self.assertEqual(out_a, out_b)
        self.assertEqual(a.pos, 3)
        self.assertEqual(len(a.kv[0]), 3)
        a.reset()
        self.assertEqual(a.pos, 0)
        self.assertEqual(a.kv[0], [])

    def test_gqa_and_int4_and_legal_schedule(self):
        spec = _spec(n_heads=4, n_kv_heads=2, head_dim=4, d_model=16, d_ff=32)
        weights = synthetic_weights(spec, seed=9)
        engine = FabricEngine(spec, weights, wformat='int4')
        logits = engine.step(0)
        self.assertEqual(len(logits), spec['vocab'])
        self.assertEqual(len(engine.kv[0][0][0]), 2)
        graph = from_transformer_spec({k: spec[k] for k in
            ('family', 'n_layers', 'd_model', 'n_heads', 'n_kv_heads',
             'head_dim', 'd_ff', 'vocab', 'seq', 'batch', 'phase')})
        schedule = compile_model(graph, profile('balanced'))
        ops = {i.op for i in schedule}
        self.assertIn('ATTENTION', ops)
        self.assertIn('CACHE_WRITE', ops)
        self.assertIn('VECTOR_OP', ops)

    def test_qwen_q_norm_path(self):
        spec = _spec(family='qwen')
        weights = synthetic_weights(spec)
        hd = spec['head_dim']
        weights['model.layers.0.self_attn.q_norm.weight'] = [1.0] * hd
        weights['model.layers.0.self_attn.k_norm.weight'] = [1.0] * hd
        engine = FabricEngine(spec, weights)
        tok = greedy_token(engine.step(4), spec['vocab'])
        self.assertTrue(0 <= tok < spec['vocab'])


if __name__ == '__main__':
    unittest.main()

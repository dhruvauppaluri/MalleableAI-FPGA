"""Measure integer-to-floating error on fresh, deterministic synthetic GQA data."""

import argparse
import json
from pathlib import Path

import numpy as np

from malleable.llm.fabric_execute import FabricEngine, greedy_token
from tests.test_fabric_decode import _spec, synthetic_weights


class FloatDecoder:
    def __init__(self, spec, weights):
        self.spec = spec
        self.weights = {name: np.asarray(value, dtype=np.float64) for name, value in weights.items()}
        self.cache = [([], []) for _ in range(spec['n_layers'])]
        self.position = 0

    @staticmethod
    def norm(x, gain, epsilon=1e-6):
        return x * gain / np.sqrt(np.mean(x**2) + epsilon)

    def rope(self, x):
        pairs = x.reshape(-1, 2)
        pairs_per_head = self.spec['head_dim'] // 2
        angles = self.position / self.spec['rope_theta'] ** (
            np.arange(pairs_per_head) / pairs_per_head)
        angles = np.tile(angles, len(pairs) // pairs_per_head)
        a, b = pairs[:, 0], pairs[:, 1]
        cosine, sine = np.cos(angles), np.sin(angles)
        return np.stack((a * cosine - b * sine, b * cosine + a * sine), axis=1).ravel()

    def project(self, name, value):
        return self.weights[name] @ value

    def step(self, token):
        hidden = self.weights['model.embed_tokens.weight'][token].copy()
        layers = []
        head_dim = self.spec['head_dim']
        epsilon = self.spec.get('rms_norm_eps', 1e-6)
        for i, (keys, values) in enumerate(self.cache):
            prefix = f'model.layers.{i}.'
            w = self.weights

            def project(kind, tensor):
                return self.project(prefix + kind + '.weight', tensor)

            x = self.norm(hidden, w[prefix + 'input_layernorm.weight'], epsilon)
            q = self.rope(project('self_attn.q_proj', x)).reshape(self.spec['n_heads'], head_dim)
            keys.append(self.rope(project('self_attn.k_proj', x)).reshape(self.spec['n_kv_heads'], head_dim))
            values.append(project('self_attn.v_proj', x).reshape(self.spec['n_kv_heads'], head_dim))
            context = []
            for j, query in enumerate(q):
                kv = j * self.spec['n_kv_heads'] // self.spec['n_heads']
                score = np.asarray(keys)[:, kv] @ query / np.sqrt(head_dim)
                attention = np.exp(score - score.max())
                context.extend((attention / attention.sum()) @ np.asarray(values)[:, kv])
            hidden = hidden + project('self_attn.o_proj', context)
            x = self.norm(hidden, w[prefix + 'post_attention_layernorm.weight'], epsilon)
            gate = project('mlp.gate_proj', x)
            up = project('mlp.up_proj', x)
            hidden = hidden + project('mlp.down_proj', gate / (1 + np.exp(-gate)) * up)
            layers.append(hidden)
        self.position += 1
        logits = self.project('lm_head.weight', self.norm(hidden, self.weights['model.norm.weight'], epsilon))
        return logits, layers


def integer_step(engine, token):
    # Capture layer boundaries without modifying the production engine.
    layers = []
    original = engine._block

    def capture(*args):
        result = original(*args)
        layers.append(result)
        return result

    engine._block = capture
    try:
        logits = engine.step(token)
    finally:
        engine._block = original
    return logits, layers


def pairs(spec, seeds):
    for seed in seeds:
        weights = synthetic_weights(spec, seed)
        tokens = np.random.default_rng(1000 + seed).integers(0, spec['vocab'], size=spec['seq'] + 1)
        a, b = FabricEngine(spec, weights), FloatDecoder(spec, weights)
        for token, target in zip(tokens, tokens[1:]):
            ai, al = integer_step(a, int(token))
            bi, bl = b.step(token)
            yield np.asarray(ai), bi, np.asarray(al), np.asarray(bl), int(target)


def scale(integer, floating, axis=None):
    return np.sum(integer * floating, axis=axis) / np.maximum(1, np.sum(integer**2, axis=axis))


def nll(logits, target):
    top = np.max(logits)
    return top + np.log(np.exp(logits - top).sum()) - logits[target]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('build/v2_synthetic_quality.json'))
    args = parser.parse_args()
    spec = _spec(n_layers=2, d_model=16, n_heads=4, n_kv_heads=2, d_ff=32, vocab=32, seq=16)
    calibration, validation = (101,), (103, 107, 109)
    ci, cf, cai, caf, _ = (np.asarray(group) for group in zip(*pairs(spec, calibration)))
    ls, acts = scale(ci, cf), scale(cai, caf, axis=(0, 2))
    scores = list(pairs(spec, validation))
    greedy = []
    for seed in validation:
        weights = synthetic_weights(spec, seed)
        a, b = FabricEngine(spec, weights), FloatDecoder(spec, weights)
        ai = bi = 2
        outputs = []
        for _ in range(8):
            ai = greedy_token(a.step(ai), spec['vocab'])
            bi = int(np.argmax(b.step(bi)[0]))
            outputs.append(ai == bi)
        greedy.append(next((i for i, equal in enumerate(outputs) if not equal), None))
    report = {
        'provenance': 'synthetic random-weight GQA diagnostic, not language model quality',
        'calibration_weight_seeds': calibration, 'validation_weight_seeds': validation,
        'teacher_forced_positions': len(scores),
        'next_token_agreement': float(np.mean([np.argmax(i) == np.argmax(f) for i, f, *_ in scores])),
        'logit_mae_after_calibration': float(np.mean([np.abs(i*ls - f) for i, f, *_ in scores])),
        'activation_mae_per_layer_after_calibration': np.mean(
            [np.abs(i*acts[:, None] - f) for _, _, i, f, _ in scores], axis=(0, 2)).tolist(),
        'synthetic_teacher_forced_integer_perplexity': float(np.exp(np.mean(
            [nll(i*ls, t) for i, _, _, _, t in scores]))),
        'synthetic_teacher_forced_float_perplexity': float(np.exp(np.mean(
            [nll(f, t) for _, f, _, _, t in scores]))),
        'first_greedy_divergence_zero_based': greedy,
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

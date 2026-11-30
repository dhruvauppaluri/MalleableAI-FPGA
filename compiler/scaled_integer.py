"""Version 2 scale-preserving reference. Runtime arithmetic is integer-only.

Offline packing produces INT8 rows, Q30 row scales, Q16 vector constants,
Q30 RoPE tables and an exponential table. This contract is opt-in.
"""
from math import isqrt
import numpy as np

Q = 1 << 16


def divide_round(value, divisor):
    """Signed round to nearest, ties away from zero; positive divisor."""
    value = np.asarray(value, dtype=np.int64)
    return np.sign(value) * ((np.abs(value) + divisor // 2) // divisor)


class ScaledIntegerDecoder:
    def __init__(self, spec, weights):
        self.spec = spec
        self.position = 0
        self.cache = [([], []) for _ in range(spec['n_layers'])]
        self.constants = {name: np.rint(value * Q).astype(np.int64)
                          for name, value in weights.items()}
        self.matrices = {}
        for name, value in weights.items():
            if value.ndim == 2:
                scale = np.maximum(np.max(np.abs(value), axis=1), 1e-12) / 127
                self.matrices[name] = (np.rint(value / scale[:, None]).astype(np.int64),
                                       np.rint(scale * (1 << 30)).astype(np.int64))
        self.exponential = np.rint(np.exp(-np.arange(4097) / 256) * (1 << 30)).astype(np.int64)
        angles = np.arange(spec['seq'])[:, None] / spec['rope_theta'] ** (
            np.arange(spec['head_dim'] // 2) / (spec['head_dim'] // 2))
        self.cosine = np.rint(np.cos(angles) * (1 << 30)).astype(np.int64)
        self.sine = np.rint(np.sin(angles) * (1 << 30)).astype(np.int64)
        self.attention_scale = round((1 << 30) / np.sqrt(spec['head_dim']))
        self.epsilon = round(spec.get('rms_norm_eps', 1e-6) * Q * Q)
        self.trace = {}

    def record(self, name, value):
        value = np.asarray(value, dtype=np.int64)
        if np.any(value > 2147483647) or np.any(value < -2147483648):
            raise OverflowError('Q16 activation overflow: ' + name)
        self.trace[name] = value.copy()
        return value

    def project(self, name, value):
        weight, scales = self.matrices[name]
        # Integer scale is Q16 units per INT8 activation step.
        activation_scale = max(1, (int(np.max(np.abs(value))) + 126) // 127)
        packed = divide_round(value, activation_scale)
        accumulator = weight @ packed
        if np.any(np.abs(accumulator) > 2147483647):
            raise OverflowError('INT32 dot-product overflow')
        # Use Python integer products to detect rather than wrap 64-bit overflow.
        products = [int(a) * int(s) * activation_scale for a, s in zip(accumulator, scales)]
        if any(abs(p) > 9223372036854775807 for p in products):
            raise OverflowError('requantization product overflow')
        return self.record(name, divide_round(products, 1 << 30))

    def norm(self, value, name):
        mean_square = sum(int(x) * int(x) for x in value) // len(value)
        denominator = max(1, isqrt(mean_square + self.epsilon))
        return self.record(name, divide_round(value * self.constants[name], denominator))

    def rope(self, value):
        pairs = value.reshape(-1, self.spec['head_dim'] // 2, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        c, s = self.cosine[self.position], self.sine[self.position]
        return divide_round(np.stack((a*c-b*s, b*c+a*s), axis=-1), 1 << 30).reshape(value.shape)

    def attention(self, query, keys, values):
        scores = divide_round(np.asarray(keys) @ query, Q)
        scores = divide_round(scores * self.attention_scale, 1 << 30)
        indices = np.minimum(4096, divide_round(scores.max() - scores, Q // 256))
        probability = self.exponential[indices]
        return divide_round(probability @ np.asarray(values), int(probability.sum()))

    def swiglu(self, gate, up):
        indices = np.minimum(4096, divide_round(np.abs(gate), Q // 256))
        exponential = self.exponential[indices]
        sigmoid = ((1 << 30) * Q + ((1 << 30) + exponential) // 2) // ((1 << 30) + exponential)
        sigmoid = np.where(gate >= 0, sigmoid, Q - sigmoid)
        return divide_round(divide_round(gate * sigmoid, Q) * up, Q)

    def step(self, token):
        if not 0 <= token < self.spec['vocab'] or self.position >= self.spec['seq']:
            raise ValueError('token or position outside model bounds')
        self.trace = {}
        hidden = self.record('embedding', self.constants['model.embed_tokens.weight'][token])
        layers = []
        hd = self.spec['head_dim']
        for i, (keys, values) in enumerate(self.cache):
            prefix = f'model.layers.{i}.'
            def project(kind, x):
                return self.project(prefix + kind + '.weight', x)
            x = self.norm(hidden, prefix + 'input_layernorm.weight')
            query = self.rope(project('self_attn.q_proj', x)).reshape(-1, hd)
            keys.append(self.rope(project('self_attn.k_proj', x)).reshape(-1, hd))
            values.append(project('self_attn.v_proj', x).reshape(-1, hd))
            context = []
            for j, q in enumerate(query):
                kv = j * self.spec['n_kv_heads'] // self.spec['n_heads']
                context.extend(self.attention(q, np.asarray(keys)[:, kv], np.asarray(values)[:, kv]))
            hidden = self.record(prefix + 'attention_residual', hidden + project('self_attn.o_proj', context))
            x = self.norm(hidden, prefix + 'post_attention_layernorm.weight')
            gate = project('mlp.gate_proj', x)
            up = project('mlp.up_proj', x)
            activation = self.record(prefix + 'swiglu', self.swiglu(gate, up))
            hidden = self.record(prefix + 'output', hidden + project('mlp.down_proj', activation))
            layers.append(hidden.copy())
        logits = self.project('lm_head.weight', self.norm(hidden, 'model.norm.weight'))
        self.position += 1
        return logits, layers

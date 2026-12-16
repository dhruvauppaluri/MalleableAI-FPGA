"""Version 2 scale-preserving reference. Runtime arithmetic is integer-only.

Offline packing produces INT8 rows, Q30 row scales, Q16 vector constants,
Q30 RoPE tables and an exponential table. This contract is opt-in.
"""
from math import isqrt
from numbers import Integral
import numpy as np

Q = 1 << 16


def integer_array(value):
    array = np.asarray(value)
    if array.dtype.kind not in 'iuO' or any(not isinstance(x, Integral) or isinstance(x, (bool, np.bool_))
                                          for x in array.flat):
        raise ValueError('integer values required')
    return array


def divide_round(value, divisor):
    """Exact signed rounding with wide intermediates and a positive divisor."""
    if not isinstance(divisor, Integral) or isinstance(divisor, (bool, np.bool_)) or divisor <= 0:
        raise ValueError('positive integer divisor required')
    array = integer_array(value)
    divisor = int(divisor)
    result = [((-1 if int(x) < 0 else 1) * ((abs(int(x)) + divisor // 2) // divisor))
              for x in array.flat]
    dtype = np.int64 if all(-(1 << 63) <= x < (1 << 63) for x in result) else object
    return np.asarray(result, dtype=dtype).reshape(array.shape)


def q16_array(value):
    array = integer_array(value)
    if any(not -(1 << 31) <= int(x) < (1 << 31) for x in array.flat):
        raise OverflowError('Q16 activation outside signed INT32')
    return array.astype(np.int64, copy=False)


def validate_model(spec, weights):
    if spec.get('family', 'llama') not in ('llama', 'tiny-dense'):
        raise ValueError('scaled decoder supports the Llama architecture')
    if spec.get('rope_scaling') or any(name.endswith('.bias') for name in weights):
        raise ValueError('scaled RoPE and projection biases require separate contracts')
    for name in ('d_model', 'd_ff', 'vocab', 'n_layers', 'n_heads', 'n_kv_heads', 'head_dim', 'seq'):
        if type(spec.get(name)) is not int or not 0 < spec[name] <= 65535:
            raise ValueError('invalid model dimension: ' + name)
    if (spec.get('batch', 1) != 1 or spec['head_dim'] not in (4, 8, 16, 32, 64, 128) or
            spec['n_heads'] * spec['head_dim'] != spec['d_model'] or
            spec['n_heads'] % spec['n_kv_heads'] or spec['seq'] > 4096 or
            spec.get('partial_rotary_factor', 1) != 1):
        raise ValueError('unsupported scaled decoder shape')
    if not spec.get('qk_norm') and any('.q_norm.' in name or '.k_norm.' in name for name in weights):
        raise ValueError('Q/K normalization weights need spec qk_norm')
    theta = spec.get('rope_theta', 10000.0)
    epsilon = spec.get('rms_norm_eps', 1e-6)
    if not np.isfinite(theta) or theta <= 0 or not np.isfinite(epsilon) or not 0 <= epsilon * Q * Q < 2**32:
        raise ValueError('invalid normalization or rotary constants')
    dim, ff, vocab = spec['d_model'], spec['d_ff'], spec['vocab']
    kv = spec['n_kv_heads'] * spec['head_dim']
    shapes = {'model.embed_tokens.weight': (vocab, dim), 'model.norm.weight': (dim,),
              'lm_head.weight': (vocab, dim)}
    for i in range(spec['n_layers']):
        prefix = f'model.layers.{i}.'
        for name, shape in {'input_layernorm': (dim,), 'post_attention_layernorm': (dim,),
                            'self_attn.q_proj': (dim, dim), 'self_attn.k_proj': (kv, dim),
                            'self_attn.v_proj': (kv, dim), 'self_attn.o_proj': (dim, dim),
                            'mlp.gate_proj': (ff, dim), 'mlp.up_proj': (ff, dim),
                            'mlp.down_proj': (dim, ff)}.items():
            shapes[prefix + name + '.weight'] = shape
        if spec.get('qk_norm'):
            # Qwen3: RMSNorm over each head of q and k, before RoPE.
            shapes[prefix + 'self_attn.q_norm.weight'] = (spec['head_dim'],)
            shapes[prefix + 'self_attn.k_norm.weight'] = (spec['head_dim'],)
    converted = {}
    for name, shape in shapes.items():
        if name not in weights:
            raise ValueError('missing tensor: ' + name)
        value = np.asarray(weights[name], dtype=np.float64)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError('invalid tensor: ' + name)
        encoded = np.rint(value * Q)
        if np.any(encoded < -(1 << 31)) or np.any(encoded >= (1 << 31)):
            raise OverflowError('Q16 parameter outside signed INT32: ' + name)
        converted[name] = value
    return converted


def layer_windows(spec):
    """Per-layer attention window: None (full) or a power-of-two position count.

    Follows the Hugging Face convention: ``layer_types`` lists
    'full_attention' / 'sliding_attention' per layer and ``sliding_window``
    gives the window. Without ``layer_types`` every layer is full.
    """
    types = spec.get('layer_types')
    if types is None:
        return [None] * spec['n_layers']
    window = spec.get('sliding_window')
    if (len(types) != spec['n_layers']
            or any(t not in ('full_attention', 'sliding_attention') for t in types)):
        raise ValueError('layer_types must name full_attention or sliding_attention per layer')
    if 'sliding_attention' in types and (type(window) is not int or window < 1
                                         or window & (window - 1) or window > 1 << 23):
        raise ValueError('sliding_window must be a power of two up to 2^23')
    return [window if t == 'sliding_attention' else None for t in types]


class ScaledIntegerDecoder:
    def __init__(self, spec, weights):
        spec = dict(spec)
        spec.setdefault('rope_theta', 10000.0)
        weights = validate_model(spec, weights)
        self.spec = spec
        self.position = 0
        self.cache = [([], []) for _ in range(spec['n_layers'])]
        self.windows = layer_windows(spec)
        self.constants = {name: np.rint(value * Q).astype(np.int64)
                          for name, value in weights.items()}
        self.matrices = {}
        for name, value in weights.items():
            if value.ndim == 2:
                scale = np.maximum(np.max(np.abs(value), axis=1), 1e-12) / 127
                encoded_scale = np.rint(scale * (1 << 30)).astype(np.int64)
                if np.any(encoded_scale >= 1 << 31):
                    raise OverflowError('Q30 matrix scale exceeds positive INT32')
                self.matrices[name] = (np.rint(value / scale[:, None]).astype(np.int64), encoded_scale)
        self.exponential = np.rint(np.exp(-np.arange(4097) / 256) * (1 << 30)).astype(np.int64)
        angles = np.arange(spec['seq'])[:, None] / spec['rope_theta'] ** (
            np.arange(spec['head_dim'] // 2) / (spec['head_dim'] // 2))
        self.cosine = np.rint(np.cos(angles) * (1 << 30)).astype(np.int64)
        self.sine = np.rint(np.sin(angles) * (1 << 30)).astype(np.int64)
        self.attention_scale = round((1 << 30) / np.sqrt(spec['head_dim']))
        self.epsilon = round(spec.get('rms_norm_eps', 1e-6) * Q * Q)
        self.trace = {}
        self.projection_trace = {}

    def record(self, name, value):
        value = q16_array(value)
        self.trace[name] = value.copy()
        return value

    def project(self, name, value):
        value = q16_array(value)
        weight, scales = self.matrices[name]
        if value.ndim != 1 or value.size == 0 or weight.shape[1] != value.size:
            raise ValueError('invalid projection input shape')
        # Integer scale is Q16 units per INT8 activation step.
        activation_scale = max(1, (int(np.max(np.abs(value))) + 126) // 127)
        packed = divide_round(value, activation_scale)
        accumulator = weight @ packed
        self.projection_trace[name + '.packed_input'] = packed.copy()
        self.projection_trace[name + '.activation_step'] = np.asarray([activation_scale], dtype=np.int64)
        self.projection_trace[name + '.accumulator'] = accumulator.copy()
        if np.any(np.abs(accumulator) > 2147483647):
            raise OverflowError('INT32 dot-product overflow')
        # Use Python integer products to detect rather than wrap 64-bit overflow.
        products = [int(a) * int(s) * activation_scale for a, s in zip(accumulator, scales)]
        if any(abs(p) >= 1 << 95 for p in products):
            raise OverflowError('requantization product exceeds signed 96 bits')
        return self.record(name, divide_round(np.asarray(products, dtype=object), 1 << 30))

    def head_norm(self, value, name):
        """RMSNorm of every head of a projection with one shared gain (QK-norm),
        the same integer arithmetic as norm(), per head."""
        hd = self.spec['head_dim']
        gains = q16_array(self.constants[name])
        heads = q16_array(value).reshape(-1, hd)
        out = []
        for head in heads:
            mean_square = sum(int(x) * int(x) for x in head) // hd
            denominator = max(1, isqrt(mean_square + self.epsilon))
            out.append(divide_round(head.astype(object) * gains, denominator))
        return q16_array(np.concatenate(out))

    def norm(self, value, name):
        value = q16_array(value)
        gains = q16_array(self.constants[name])
        if value.ndim != 1 or not value.size or value.shape != gains.shape:
            raise ValueError('invalid normalization input shape')
        mean_square = sum(int(x) * int(x) for x in value) // len(value)
        denominator = max(1, isqrt(mean_square + self.epsilon))
        return self.record(name, divide_round(value.astype(object) * gains, denominator))

    def rope(self, value):
        value = q16_array(value)
        if value.ndim != 1 or not value.size or value.size % self.spec['head_dim']:
            raise ValueError('invalid rotary input shape')
        if not 0 <= self.position < self.spec['seq']:
            raise ValueError('rotary position outside bounds')
        pairs = value.astype(object).reshape(-1, self.spec['head_dim'] // 2, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        c, s = self.cosine[self.position], self.sine[self.position]
        return q16_array(divide_round(np.stack((a*c-b*s, b*c+a*s), axis=-1), 1 << 30).reshape(value.shape))

    def attention(self, query, keys, values):
        query, keys, values = q16_array(query), q16_array(keys), q16_array(values)
        if (query.ndim != 1 or keys.ndim != 2 or keys.shape != values.shape or
                not keys.shape[0] or keys.shape[0] > 4096 or keys.shape[1] != query.size):
            raise ValueError('invalid attention shapes')
        scores = divide_round(keys.astype(object) @ query, Q)
        scores = divide_round(scores.astype(object) * self.attention_scale, 1 << 30)
        differences = int(scores.max()) - scores.astype(object)
        indices = np.minimum(4096, divide_round(differences, Q // 256)).astype(np.int64)
        probability = self.exponential[indices]
        return q16_array(divide_round(probability.astype(object) @ values, int(probability.sum())))

    def swiglu(self, gate, up):
        gate, up = q16_array(gate), q16_array(up)
        if gate.ndim != 1 or gate.shape != up.shape or not gate.size:
            raise ValueError('invalid SwiGLU shape')
        indices = np.minimum(4096, divide_round(np.abs(gate), Q // 256))
        exponential = self.exponential[indices]
        sigmoid = ((1 << 30) * Q + ((1 << 30) + exponential) // 2) // ((1 << 30) + exponential)
        sigmoid = np.where(gate >= 0, sigmoid, Q - sigmoid)
        return q16_array(divide_round(divide_round(gate * sigmoid, Q).astype(object) * up, Q))

    def step(self, token):
        if (not isinstance(token, Integral) or isinstance(token, (bool, np.bool_)) or
                not 0 <= token < self.spec['vocab'] or not 0 <= self.position < self.spec['seq']):
            raise ValueError('token or position outside model bounds')
        lengths = [(len(keys), len(values)) for keys, values in self.cache]
        old_trace = self.trace
        old_projection_trace = self.projection_trace
        try:
            return self._step(int(token))
        except Exception:
            for (keys, values), (nk, nv) in zip(self.cache, lengths):
                del keys[nk:]
                del values[nv:]
            self.trace = old_trace
            self.projection_trace = old_projection_trace
            raise

    def _step(self, token):
        self.trace = {}
        self.projection_trace = {}
        hidden = self.record('embedding', self.constants['model.embed_tokens.weight'][token])
        layers = []
        hd = self.spec['head_dim']
        for i, (keys, values) in enumerate(self.cache):
            prefix = f'model.layers.{i}.'
            def project(kind, x):
                return self.project(prefix + kind + '.weight', x)
            x = self.norm(hidden, prefix + 'input_layernorm.weight')
            q_proj, k_proj = project('self_attn.q_proj', x), project('self_attn.k_proj', x)
            if self.spec.get('qk_norm'):
                q_proj = self.record(prefix + 'query_norm', self.head_norm(q_proj, prefix + 'self_attn.q_norm.weight'))
                k_proj = self.record(prefix + 'key_norm', self.head_norm(k_proj, prefix + 'self_attn.k_norm.weight'))
            query = self.record(prefix + 'query_rotary', self.rope(q_proj)).reshape(-1, hd)
            keys.append(self.record(prefix + 'key_rotary', self.rope(k_proj)).reshape(-1, hd))
            values.append(project('self_attn.v_proj', x).reshape(-1, hd))
            context = []
            # A sliding-window layer attends over its last `window` positions.
            first = 0 if self.windows[i] is None else max(0, len(keys) - self.windows[i])
            for j, q in enumerate(query):
                kv = j * self.spec['n_kv_heads'] // self.spec['n_heads']
                context.extend(self.attention(q, np.asarray(keys)[first:, kv], np.asarray(values)[first:, kv]))
            context = self.record(prefix + 'attention_context', context)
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

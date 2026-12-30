"""Version 2 scale-preserving reference. Runtime arithmetic is integer-only.

Offline packing produces INT8 rows, Q30 row scales, Q16 vector constants,
Q30 RoPE tables and an exponential table. This contract is opt-in.
"""
from math import isqrt
from numbers import Integral
import numpy as np

from . import kv8, two_stage_head

Q = 1 << 16


def integer_array(value):
    array = np.asarray(value)
    if array.dtype.kind in 'iu':
        return array
    if array.dtype.kind != 'O' or any(not isinstance(x, Integral) or isinstance(x, (bool, np.bool_))
                                          for x in array.flat):
        raise ValueError('integer values required')
    return array


def divide_round(value, divisor):
    """Exact signed rounding with wide intermediates and a positive divisor."""
    if not isinstance(divisor, Integral) or isinstance(divisor, (bool, np.bool_)) or divisor <= 0:
        raise ValueError('positive integer divisor required')
    array = integer_array(value)
    divisor = int(divisor)
    if array.dtype.kind == 'i' and divisor <= 2**62 and (not array.size or
            max(abs(int(array.min())), abs(int(array.max()))) + divisor // 2 < 2**63):
        wide = array.astype(np.int64, copy=False)
        return np.sign(wide) * ((np.abs(wide) + divisor // 2) // divisor)
    result = [((-1 if int(x) < 0 else 1) * ((abs(int(x)) + divisor // 2) // divisor))
              for x in array.flat]
    dtype = np.int64 if all(-(1 << 63) <= x < (1 << 63) for x in result) else object
    return np.asarray(result, dtype=dtype).reshape(array.shape)


def q16_array(value):
    array = integer_array(value)
    if array.dtype.kind in 'iu':
        if array.size and (int(array.min()) < -(1 << 31) or int(array.max()) >= (1 << 31)):
            raise OverflowError('Q16 activation outside signed INT32')
    elif any(not -(1 << 31) <= int(x) < (1 << 31) for x in array.flat):
        raise OverflowError('Q16 activation outside signed INT32')
    return array.astype(np.int64, copy=False)


def score_capacity(spec):
    capacity = spec.get('score_words', 4096)
    if type(capacity) is not int or capacity not in (4096, 8192, 16384, 32768):
        raise ValueError('unsupported score_words')
    return capacity


def rotary_width(spec):
    factor = spec.get('partial_rotary_factor', 1)
    if type(factor) not in (int, float) or not 0 < factor <= 1:
        raise ValueError('invalid partial_rotary_factor')
    width = factor * spec['head_dim']
    if width < 2 or width % 2:
        raise ValueError('rotary prefix must contain whole pairs')
    return int(width)


def feed_forward_parts(spec):
    """Name prefixes of the feed-forward blocks of a layer (ADR-0029)."""
    parts = spec.get('ff_parts', 1)
    if type(parts) is not int or not 1 <= parts <= 8:
        raise ValueError('invalid number of feed-forward parts')
    return ['mlp.', *(f'mlp.part{i}.' for i in range(1, parts))]


def split_feed_forward(spec, weights, parts):
    """Cut the feed-forward block of every layer into `parts` narrower ones that are added up (ADR-0029).

    down(act(gate x) * up x) is a sum over its hidden columns, so in real numbers nothing changes. In the integer
    contract every part has its own activation steps and its own matrix scales, and each sum is a Q16 addition.
    """
    if spec.get('ff_parts', 1) != 1 or spec['d_ff'] % parts:
        raise ValueError('the feed-forward width must divide evenly, once')
    width, spec, out = spec['d_ff'] // parts, dict(spec), dict(weights)
    spec.update(d_ff=width, ff_parts=parts)
    for layer in range(spec['n_layers']):
        for kind in ('gate_proj', 'up_proj', 'down_proj'):
            whole = np.asarray(out.pop(f'model.layers.{layer}.mlp.{kind}.weight'))
            for i, part in enumerate(feed_forward_parts(spec)):
                span = slice(i * width, (i + 1) * width)
                out[f'model.layers.{layer}.{part}{kind}.weight'] = whole[:, span] if kind == 'down_proj' else whole[span]
    return spec, out


def validate_model(spec, weights):
    if spec.get('family', 'llama') not in ('llama', 'tiny-dense'):
        raise ValueError('scaled decoder supports the Llama architecture')
    if spec.get('rope_scaling') or any(name.endswith('.bias') for name in weights):
        raise ValueError('scaled RoPE and projection biases require separate contracts')
    for name in ('d_model', 'd_ff', 'vocab', 'n_layers', 'n_heads', 'n_kv_heads', 'head_dim', 'seq'):
        if type(spec.get(name)) is not int or not 0 < spec[name] <= (0xffffffff if name == 'vocab' else 65535):
            raise ValueError('invalid model dimension: ' + name)
    if (spec.get('batch', 1) != 1 or spec['head_dim'] not in (4, 8, 16, 32, 64, 128, 256) or
            spec['n_heads'] * spec['head_dim'] > 65535 or
            spec['n_heads'] % spec['n_kv_heads'] or spec['seq'] > score_capacity(spec)):
        raise ValueError('unsupported scaled decoder shape')
    if not spec.get('qk_norm') and any('.q_norm.' in name or '.k_norm.' in name for name in weights):
        raise ValueError('Q/K normalization weights need spec qk_norm')
    rotary = rotary_width(spec)
    theta = spec.get('rope_theta', 10000.0)
    epsilon = spec.get('rms_norm_eps', 1e-6)
    if not np.isfinite(theta) or theta <= 0 or not np.isfinite(epsilon) or not 0 <= epsilon * Q * Q < 2**32:
        raise ValueError('invalid normalization or rotary constants')
    dim, ff, vocab = spec['d_model'], spec['d_ff'], spec['vocab']
    attention = spec['n_heads'] * spec['head_dim']
    layout = spec.get('rope_layout', 'adjacent')
    if layout not in ('adjacent', 'half_split'):
        raise ValueError('unsupported rope_layout')
    if spec.get('tie_word_embeddings') and 'model.embed_tokens.weight' in weights:
        embedding = weights['model.embed_tokens.weight']
        if 'lm_head.weight' in weights and not np.array_equal(weights['lm_head.weight'], embedding):
            raise ValueError('tied output differs from embedding')
        weights = {**weights, 'lm_head.weight': embedding}
    kv = spec['n_kv_heads'] * spec['head_dim']
    shapes = {'model.embed_tokens.weight': (vocab, dim), 'model.norm.weight': (dim,),
              'lm_head.weight': (vocab, dim)}
    for i in range(spec['n_layers']):
        prefix = f'model.layers.{i}.'
        for name, shape in {'input_layernorm': (dim,), 'post_attention_layernorm': (dim,),
                            'self_attn.q_proj': (attention, dim), 'self_attn.k_proj': (kv, dim),
                            'self_attn.v_proj': (kv, dim), 'self_attn.o_proj': (dim, attention),
                            **{part + kind: (dim, ff) if kind == 'down_proj' else (ff, dim) for part in feed_forward_parts(spec)
                               for kind in ('gate_proj', 'up_proj', 'down_proj')}}.items():
            shapes[prefix + name + '.weight'] = shape
        if spec.get('qk_norm'):
            # Qwen3: RMSNorm over each head of q and k, before RoPE.
            shapes[prefix + 'self_attn.q_norm.weight'] = (spec['head_dim'],)
            shapes[prefix + 'self_attn.k_norm.weight'] = (spec['head_dim'],)
    embedding_scale = spec.get('embedding_scale', 1.0)
    gain_offset = spec.get('norm_gain_offset', 0.0)
    if not np.isfinite(embedding_scale) or embedding_scale <= 0 or not np.isfinite(gain_offset):
        raise ValueError('invalid offline fold')
    if spec.get('activation', 'swiglu') not in ('swiglu', 'geglu'):
        raise ValueError('unsupported gated activation')
    converted = {}
    for name, shape in shapes.items():
        if name not in weights:
            raise ValueError('missing tensor: ' + name)
        if name == 'lm_head.weight' and spec.get('tie_word_embeddings') and embedding_scale == 1:
            converted[name] = converted['model.embed_tokens.weight']
            continue
        value = np.asarray(weights[name], dtype=np.float64)
        if value.shape != shape or not np.all(np.isfinite(value)):
            raise ValueError('invalid tensor: ' + name)
        if name == 'model.embed_tokens.weight' and embedding_scale != 1:
            value = value * embedding_scale
        if value.ndim == 1 and gain_offset:
            value = value + gain_offset
        if np.rint(value.min() * Q) < -(1 << 31) or np.rint(value.max() * Q) >= (1 << 31):
            raise OverflowError('Q16 parameter outside signed INT32: ' + name)
        # Convert each head independently. V and the context consumed by O
        # retain their original order. Shared RMS gains follow Q and K.
        if layout == 'half_split' and name.endswith(('.q_proj.weight', '.k_proj.weight',
                                                     '.q_norm.weight', '.k_norm.weight')):
            hd = spec['head_dim']
            order = np.arange(hd)
            order[:rotary] = np.arange(rotary).reshape(2, -1).T.ravel()
            value = value.reshape(-1, hd, *shape[1:])[:, order].reshape(shape)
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


def cache_shifts(spec):
    """Shifts of the 8-bit cache (spec kv_shifts), or None for a Q16 cache."""
    if spec.get('kv_shifts') is None:
        return None
    shifts = np.asarray(spec['kv_shifts'])
    if (shifts.dtype.kind not in 'iu' or shifts.min() < 0 or shifts.max() > kv8.MAX_SHIFT or
            shifts.shape != (spec['n_layers'], 2, spec['n_kv_heads'], spec['head_dim'])):
        raise ValueError('kv_shifts must hold one shift per layer, key/value, head and channel')
    return shifts.astype(np.int64)


def scaled_rows(value):
    """A matrix as signed bytes and one Q30 scale a row."""
    # Bound temporaries even for six-figure vocabularies. Activation
    # vectors remain int64, so matmul still accumulates in int64.
    rows = np.empty(value.shape, dtype=np.int8)
    scales = np.empty(len(value), dtype=np.int64)
    for first in range(0, len(value), 2048):
        span = slice(first, first + 2048)
        part = np.asarray(value[span], dtype=np.float64)    # the same bytes for any input format
        scale = np.maximum(np.max(np.abs(part), axis=1), 1e-12) / 127
        scales[span] = np.rint(scale * (1 << 30)).astype(np.int64)
        if np.any(scales[span] >= 1 << 31):
            raise OverflowError('Q30 matrix scale exceeds positive INT32')
        rows[span] = np.rint(part / scale[:, None]).astype(np.int8)
    return rows, scales


class ScaledIntegerDecoder:
    def __init__(self, spec, weights):
        spec = dict(spec)
        spec.setdefault('rope_theta', 10000.0)
        weights = validate_model(spec, weights)
        self.spec = spec
        self.position = 0
        self.attention_layer = 0
        self.cache = [([], []) for _ in range(spec['n_layers'])]
        self.windows = layer_windows(spec)
        # ADR-0019: shifts of an 8-bit cache, [layer, key/value, head, channel].
        self.kv_shifts = cache_shifts(spec)
        self.constants = {}
        self.matrices = {}
        self.native_projection = None
        for name, value in weights.items():
            if value.ndim == 1 or name == 'model.embed_tokens.weight':
                self.constants[name] = np.rint(value * Q).astype(np.int32)
                continue
            rows, scales = scaled_rows(value)
            self.matrices[name] = (rows, scales)
            # weight_correction=False keeps only the finer input (ADR-0020).
            if (spec.get('residual_projection') and spec.get('weight_correction', True)
                    and name.startswith('model.layers.')):
                low = np.empty_like(rows)
                low_scales = np.empty_like(scales)
                for first in range(0, len(value), 2048):
                    span = slice(first, first + 2048)
                    residual = value[span] - rows[span] * (scales[span, None] / (1 << 30))
                    scale = np.maximum(np.max(np.abs(residual), axis=1), 1e-12) / 127
                    low_scales[span] = np.rint(scale * (1 << 30)).astype(np.int64)
                    low[span] = np.rint(residual / scale[:, None]).astype(np.int8)
                self.matrices[name + '.low'] = (low, low_scales)
        # ADR-0024: the head by which `token` is picked without reading all of it.
        self.quick = self.token = None
        if spec.get('head_basis') is not None:
            self.order = two_stage_head.spread_order(spec['vocab'])
            self.quick, basis = two_stage_head.quick_head(weights['lm_head.weight'], spec['head_basis'])
            self.matrices['head_basis'] = scaled_rows(basis)
        self.exponential = np.rint(np.exp(-np.arange(4097) / 256) * (1 << 30)).astype(np.int64)
        self.activation = spec.get('activation', 'swiglu')
        self.gate_table = self.exponential
        if self.activation == 'geglu':
            x = np.arange(4097) / 256
            self.gate_table = np.rint(np.exp(-2 * np.sqrt(2 / np.pi) *
                                            (x + 0.044715 * x**3)) * (1 << 30)).astype(np.int64)
        bases = spec.get('layer_rope_theta', [spec['rope_theta']] * spec['n_layers'])
        if (not isinstance(bases, (list, tuple)) or len(bases) != spec['n_layers'] or
                any(not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0 for v in bases)):
            raise ValueError('invalid layer_rope_theta')
        pairs = rotary_width(spec) // 2
        tables = {}
        for theta in set(bases):
            angles = np.zeros((spec['seq'], spec['head_dim'] // 2))
            angles[:, :pairs] = np.arange(spec['seq'])[:, None] / theta ** (np.arange(pairs) / pairs)
            tables[theta] = tuple(np.rint(fn(angles) * (1 << 30)).astype(np.int64)
                                  for fn in (np.cos, np.sin))
        self.rotary = [tables[v] for v in bases]
        self.cosine, self.sine = self.rotary[0]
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
        def restore(pair, vector, step):
            matrix, row_scales = pair
            if self.native_projection is not None:
                return self.native_projection(matrix, row_scales, vector, step)
            dot = matrix @ vector
            if np.any(np.abs(dot) > 2147483647):
                raise OverflowError('INT32 dot-product overflow')
            products = [int(a) * int(s) * step for a, s in zip(dot, row_scales)]
            if any(abs(p) >= 1 << 95 for p in products):
                raise OverflowError('requantization product exceeds signed 96 bits')
            return dot, q16_array(divide_round(np.asarray(products, dtype=object), 1 << 30))

        accumulator, result = restore((weight, scales), packed, activation_scale)
        self.projection_trace[name + '.packed_input'] = packed.copy()
        self.projection_trace[name + '.activation_step'] = np.asarray([activation_scale], dtype=np.int64)
        self.projection_trace[name + '.accumulator'] = accumulator.copy()
        if self.spec.get('residual_projection') and name.startswith('model.layers.'):
            error = value - packed * activation_scale
            low_step = max(1, (int(np.max(np.abs(error))) + 126) // 127)
            low_input = divide_round(error, low_step)
            if name + '.low' in self.matrices:
                result = q16_array(result + restore(self.matrices[name + '.low'], packed, activation_scale)[1])
            _, dx = restore((weight, scales), low_input, low_step)
            result = result + dx
        return self.record(name, result)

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
            out.append(divide_round(head * gains, denominator))
        return q16_array(np.concatenate(out))

    def norm(self, value, name):
        value = q16_array(value)
        gains = q16_array(self.constants[name])
        if value.ndim != 1 or not value.size or value.shape != gains.shape:
            raise ValueError('invalid normalization input shape')
        mean_square = sum(int(x) * int(x) for x in value) // len(value)
        denominator = max(1, isqrt(mean_square + self.epsilon))
        return self.record(name, divide_round(value * gains, denominator))

    def rope(self, value):
        value = q16_array(value)
        if value.ndim != 1 or not value.size or value.size % self.spec['head_dim']:
            raise ValueError('invalid rotary input shape')
        if not 0 <= self.position < self.spec['seq']:
            raise ValueError('rotary position outside bounds')
        pairs = value.reshape(-1, self.spec['head_dim'] // 2, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        cosine, sine = self.cosine, self.sine
        if 'layer_rope_theta' in self.spec:
            cosine, sine = self.rotary[self.attention_layer]
        c, s = cosine[self.position], sine[self.position]
        return q16_array(divide_round(np.stack((a*c-b*s, b*c+a*s), axis=-1), 1 << 30).reshape(value.shape))

    def attention(self, query, keys, values):
        query, keys, values = q16_array(query), q16_array(keys), q16_array(values)
        if (query.ndim != 1 or keys.ndim != 2 or keys.shape != values.shape or
                not keys.shape[0] or keys.shape[0] > score_capacity(getattr(self, 'spec', {})) or keys.shape[1] != query.size):
            raise ValueError('invalid attention shapes')
        # Use int64 only with a proven bound. Preserve arbitrary-width
        # products for adversarial inputs near the signed Q16 endpoints.
        dot_bound = int(np.abs(keys).max()) * int(np.abs(query).max()) * query.size
        rows = keys if dot_bound < 2**63 else keys.astype(object)
        scores = divide_round(rows @ query, Q)
        if int(np.abs(scores).max()) * self.attention_scale >= 2**63:
            scores = scores.astype(object)
        scores = divide_round(scores * self.attention_scale, 1 << 30)
        differences = int(scores.max()) - scores
        indices = np.minimum(4096, divide_round(differences, Q // 256)).astype(np.int64)
        probability = self.exponential[indices]
        total = int(probability.sum())
        if total * int(np.abs(values).max()) >= 2**63:
            probability = probability.astype(object)
        return q16_array(divide_round(probability @ values, total))

    def swiglu(self, gate, up):
        gate, up = q16_array(gate), q16_array(up)
        if gate.ndim != 1 or gate.shape != up.shape or not gate.size:
            raise ValueError('invalid SwiGLU shape')
        indices = np.minimum(4096, divide_round(np.abs(gate), Q // 256))
        exponential = self.gate_table[indices]
        sigmoid = ((1 << 30) * Q + ((1 << 30) + exponential) // 2) // ((1 << 30) + exponential)
        sigmoid = np.where(gate >= 0, sigmoid, Q - sigmoid)
        return q16_array(divide_round(divide_round(gate * sigmoid, Q) * up, Q))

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
            self.attention_layer = i
            query = self.record(prefix + 'query_rotary', self.rope(q_proj)).reshape(-1, hd)
            key = self.record(prefix + 'key_rotary', self.rope(k_proj)).reshape(-1, hd)
            value = project('self_attn.v_proj', x).reshape(-1, hd)
            shifts = None if self.kv_shifts is None else self.kv_shifts[i]
            keys.append(key if shifts is None else kv8.pack(key, shifts[0]))
            values.append(value if shifts is None else kv8.pack(value, shifts[1]))
            context = []
            # A sliding-window layer attends over its last `window` positions.
            first = 0 if self.windows[i] is None else max(0, len(keys) - self.windows[i])
            history_k, history_v = np.asarray(keys)[first:], np.asarray(values)[first:]
            for j, q in enumerate(query):
                kv = j * self.spec['n_kv_heads'] // self.spec['n_heads']
                if shifts is None:
                    context.extend(self.attention(q, history_k[:, kv], history_v[:, kv]))
                else:
                    context.extend(kv8.attend(q, history_k[:, kv], history_v[:, kv], shifts[0, kv], shifts[1, kv]))
            context = self.record(prefix + 'attention_context', context)
            hidden = self.record(prefix + 'attention_residual', hidden + project('self_attn.o_proj', context))
            x = self.norm(hidden, prefix + 'post_attention_layernorm.weight')
            for part in feed_forward_parts(self.spec):
                gate = project(part + 'gate_proj', x)
                up = project(part + 'up_proj', x)
                activation = self.record(prefix + part[4:] + self.activation, self.swiglu(gate, up))
                hidden = self.record(prefix + 'output', hidden + project(part + 'down_proj', activation))
            layers.append(hidden.copy())
        final = self.norm(hidden, 'model.norm.weight')
        logits = self.project('lm_head.weight', final)
        if self.quick is None:
            self.token = int(np.argmax(logits))
        else:
            reduced = self.project('head_basis', final)
            reduced = divide_round(reduced, max(1, (int(np.max(np.abs(reduced))) + 126) // 127))
            scores = self.quick.astype(np.int32) @ reduced.astype(np.int32)
            self.token = int(self.order[two_stage_head.pick(scores[self.order], logits[self.order])])
        self.position += 1
        return logits, layers

"""INT8 transformer step on V2 integer ops (RMSNorm, RoPE, streaming attn, KV, SwiGLU).

Host numpy/list GEMM uses the dense numeric contract. Not OpenTPU. Not board RTL.
"""
from verification.integer_ops import (
    apply_rope, clamp_i8, logits_i32, matvec_i8, requant_params, rmsnorm_gains,
    streaming_attention, swiglu_i8,
)


def _as_rows(matrix):
    return [list(map(float, row)) for row in matrix]


def _quantize_matrix(matrix, wformat):
    peak = 0.0
    for row in matrix:
        for v in row:
            a = abs(float(v))
            if a > peak:
                peak = a
    limit = 7.0 if wformat == 'int4' else 127.0
    scale = (limit / peak) if peak else 1.0
    rows = []
    for row in matrix:
        qrow = [clamp_i8(int(round(float(v) * scale))) for v in row]
        if wformat == 'int4':
            qrow = [max(-8, min(7, x)) for x in qrow]
        rows.append(qrow)
    mult, shift = requant_params(rows)
    return {'w': rows, 'multiplier': mult, 'shift': shift}


def _quantize_gain(vec):
    return [max(1, min(32767, int(round(float(v) * 256.0)))) for v in vec]


def _tensor(weights, *names):
    for name in names:
        if name in weights:
            return weights[name]
    raise KeyError('missing tensor ' + names[0])


def _layer_prefix(i):
    return f'model.layers.{i}'


class FabricEngine:
    """Greedy integer decode with append-only KV. Weights are quantized once."""

    def __init__(self, spec, weights, wformat='int8'):
        if wformat not in ('int8', 'int4'):
            raise ValueError('fabric decode supports int8 and int4')
        self.spec = dict(spec)
        self.wformat = wformat
        self.pos = 0
        self.kv = [[] for _ in range(spec['n_layers'])]
        self.pack = self._pack(weights)

    def _pack(self, weights):
        spec = self.spec
        fmt = self.wformat
        embed = _as_rows(_tensor(weights, 'model.embed_tokens.weight'))
        packed = {
            'embed': _quantize_matrix(embed, fmt)['w'],
            'final_norm': _quantize_gain(_tensor(weights, 'model.norm.weight')),
            'layers': [],
        }
        try:
            head = _as_rows(_tensor(weights, 'lm_head.weight'))
        except KeyError:
            head = embed
        qh = _quantize_matrix(head, fmt)
        packed['lm_head'] = qh
        for i in range(spec['n_layers']):
            p = _layer_prefix(i)
            attn = p + '.self_attn'
            mlp = p + '.mlp'
            layer = {
                'n1': _quantize_gain(_tensor(weights, p + '.input_layernorm.weight')),
                'n2': _quantize_gain(_tensor(weights, p + '.post_attention_layernorm.weight')),
                'q': _quantize_matrix(_as_rows(_tensor(weights, attn + '.q_proj.weight')), fmt),
                'k': _quantize_matrix(_as_rows(_tensor(weights, attn + '.k_proj.weight')), fmt),
                'v': _quantize_matrix(_as_rows(_tensor(weights, attn + '.v_proj.weight')), fmt),
                'o': _quantize_matrix(_as_rows(_tensor(weights, attn + '.o_proj.weight')), fmt),
                'gate': _quantize_matrix(_as_rows(_tensor(weights, mlp + '.gate_proj.weight')), fmt),
                'up': _quantize_matrix(_as_rows(_tensor(weights, mlp + '.up_proj.weight')), fmt),
                'down': _quantize_matrix(_as_rows(_tensor(weights, mlp + '.down_proj.weight')), fmt),
            }
            try:
                layer['q_norm'] = _quantize_gain(_tensor(weights, attn + '.q_norm.weight'))
                layer['k_norm'] = _quantize_gain(_tensor(weights, attn + '.k_norm.weight'))
            except KeyError:
                layer['q_norm'] = layer['k_norm'] = None
            packed['layers'].append(layer)
        return packed

    def reset(self):
        self.pos = 0
        self.kv = [[] for _ in range(self.spec['n_layers'])]

    def step(self, token_id):
        spec = self.spec
        vocab = spec['vocab']
        if type(token_id) is not int or token_id < 0 or token_id >= vocab:
            raise ValueError('token id outside vocabulary')
        if self.pos >= spec['seq']:
            raise ValueError('KV cache full')
        h = list(self.pack['embed'][token_id])
        theta = float(spec.get('rope_theta') or 1000000.0)
        rotary = spec['head_dim']
        partial = float(spec.get('partial_rotary_factor') or 1.0)
        if 0 < partial < 1:
            rotary = max(2, int(spec['head_dim'] * partial) & ~1)
        for li, layer in enumerate(self.pack['layers']):
            h = self._block(h, layer, li, theta, rotary)
        h = rmsnorm_gains(h, self.pack['final_norm'])
        logits = logits_i32(self.pack['lm_head']['w'], h)
        self.pos += 1
        return logits

    def _block(self, hidden, layer, li, theta, rotary):
        spec = self.spec
        x = rmsnorm_gains(hidden, layer['n1'])
        q = matvec_i8(layer['q']['w'], x, layer['q']['multiplier'], layer['q']['shift'])
        k = matvec_i8(layer['k']['w'], x, layer['k']['multiplier'], layer['k']['shift'])
        v = matvec_i8(layer['v']['w'], x, layer['v']['multiplier'], layer['v']['shift'])
        nh, nkv, hd = spec['n_heads'], spec['n_kv_heads'], spec['head_dim']
        qs = _split_heads(q, nh, hd)
        ks = _split_heads(k, nkv, hd)
        vs = _split_heads(v, nkv, hd)
        if layer['q_norm'] is not None:
            qs = [rmsnorm_gains(h, layer['q_norm']) for h in qs]
            ks = [rmsnorm_gains(h, layer['k_norm']) for h in ks]
        qs = [apply_rope(h, self.pos, theta, rotary) for h in qs]
        ks = [apply_rope(h, self.pos, theta, rotary) for h in ks]
        self.kv[li].append((ks, vs))
        ctx = []
        for hi, qh in enumerate(qs):
            kv_i = hi * nkv // nh
            keys = [step[0][kv_i] for step in self.kv[li]]
            values = [step[1][kv_i] for step in self.kv[li]]
            ctx.extend(streaming_attention(qh, keys, values))
        attn_out = matvec_i8(layer['o']['w'], ctx, layer['o']['multiplier'], layer['o']['shift'])
        from verification.integer_ops import residual
        r1 = residual(hidden, attn_out)
        n2 = rmsnorm_gains(r1, layer['n2'])
        gate = matvec_i8(layer['gate']['w'], n2, layer['gate']['multiplier'], layer['gate']['shift'])
        up = matvec_i8(layer['up']['w'], n2, layer['up']['multiplier'], layer['up']['shift'])
        mlp = [swiglu_i8(g, u) for g, u in zip(gate, up)]
        down = matvec_i8(layer['down']['w'], mlp, layer['down']['multiplier'], layer['down']['shift'])
        return residual(r1, down)


def _split_heads(vec, n_heads, head_dim):
    if len(vec) != n_heads * head_dim:
        raise ValueError('projection width does not match heads')
    return [vec[i * head_dim:(i + 1) * head_dim] for i in range(n_heads)]


def greedy_token(logits, vocab):
    best, idx = logits[0], 0
    for i in range(1, min(vocab, len(logits))):
        if logits[i] > best:
            best, idx = logits[i], i
    return idx

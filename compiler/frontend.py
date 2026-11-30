"""Architecture-family frontend. Dimensions come from metadata, not Qwen RTL."""
from .graph import Graph, Node

FAMILIES = ('qwen', 'llama', 'gemma', 'mistral', 'lfm', 'tiny-dense')


def from_transformer_spec(spec):
    required = ('family', 'n_layers', 'd_model', 'n_heads', 'n_kv_heads',
                'head_dim', 'd_ff', 'vocab', 'seq', 'batch', 'phase')
    missing = [k for k in required if k not in spec]
    if missing:
        raise ValueError('transformer spec missing ' + ','.join(missing))
    family = spec['family']
    if family not in FAMILIES:
        raise ValueError('unsupported model family')
    if spec['phase'] not in ('prefill', 'decode'):
        raise ValueError('phase must be prefill or decode')
    for key in required[1:-1]:
        if type(spec[key]) is not int or spec[key] < 1:
            raise ValueError('invalid ' + key)
    if spec['n_kv_heads'] > spec['n_heads'] or spec['n_heads'] % spec['n_kv_heads']:
        raise ValueError('head counts must describe GQA/MHA')

    attn = 'attention'
    if spec['n_kv_heads'] == 1:
        attn = 'mqa'
    elif spec['n_kv_heads'] < spec['n_heads']:
        attn = 'gqa'

    nodes = [Node('embed', 'embed', ('tokens',), ('h0',), {'dim': spec['d_model']})]
    hidden = 'h0'
    for layer in range(spec['n_layers']):
        prefix = f'L{layer}'
        nodes += [
            Node('rms_norm', prefix + '_n1', (hidden,), (prefix + '_n1',), {'dim': spec['d_model']}),
            Node('qkv', prefix + '_qkv', (prefix + '_n1',), (prefix + '_qkv',),
                 {'heads': spec['n_heads'], 'kv_heads': spec['n_kv_heads'], 'head_dim': spec['head_dim']}),
            Node('rope', prefix + '_rope', (prefix + '_qkv',), (prefix + '_rope',), {'head_dim': spec['head_dim']}),
            Node(attn, prefix + '_attn', (prefix + '_rope', 'kv'), (prefix + '_attn',),
                 {'seq': spec['seq'], 'causal': True}),
            Node('out_proj', prefix + '_o', (prefix + '_attn',), (prefix + '_o',), {'dim': spec['d_model']}),
            Node('residual', prefix + '_r1', (hidden, prefix + '_o'), (prefix + '_r1',)),
            Node('rms_norm', prefix + '_n2', (prefix + '_r1',), (prefix + '_n2',), {'dim': spec['d_model']}),
            Node('swiglu', prefix + '_mlp', (prefix + '_n2',), (prefix + '_mlp',), {'d_ff': spec['d_ff']}),
            Node('residual', prefix + '_r2', (prefix + '_r1', prefix + '_mlp'), (prefix + '_h',)),
        ]
        hidden = prefix + '_h'
    nodes += [
        Node('rms_norm', 'final_norm', (hidden,), ('final',), {'dim': spec['d_model']}),
        Node('lm_head', 'lm_head', ('final',), ('logits',), {'vocab': spec['vocab']}),
        Node('argmax', 'argmax', ('logits',), ('token',), {}),
    ]
    return Graph(family, nodes, dict(spec))

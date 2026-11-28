"""Analytical fusion ablations. Not Fmax, not AXI board measurements."""
from .frontend import from_transformer_spec
from .scheduling import compile_model
from .cost_model import estimate
from .fabric import FabricConfig


def compare_fusion(spec, config=None):
    config = config or FabricConfig()
    graph = from_transformer_spec(spec)
    fused = compile_model(graph, config, fuse=True, prefetch=True)
    plain = compile_model(graph, config, fuse=False, prefetch=True)
    fused_cost = estimate(fused, config)
    plain_cost = estimate(plain, config)
    return {
        'fused_ops': len(fused),
        'plain_ops': len(plain),
        'fused_exposed': fused_cost['exposed_cycles'],
        'plain_exposed': plain_cost['exposed_cycles'],
        'exposed_delta': fused_cost['exposed_cycles'] - plain_cost['exposed_cycles'],
        'has_qkv_rope': any('+rope' in i.target for i in fused),
        'has_residual_norm': any('+rms_norm' in i.target for i in fused),
        'has_swiglu_silu': any(i.op == 'VECTOR_OP' and i.meta.get('op') == 'swiglu' for i in fused),
        'provenance': 'analytical host schedule; not Fmax; not AXI',
    }

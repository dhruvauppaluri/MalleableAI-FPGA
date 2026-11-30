from .fabric import FabricConfig, legal_config
from .isa import Instr
from .passes import fuse_qkv_rope, fuse_residual_norm, inject_prefetch, tile_attention


def compile_model(graph, config, prefetch=True, fuse=True):
    if not legal_config(config):
        raise ValueError('compiler refused illegal fabric configuration')
    work = fuse_qkv_rope(graph) if fuse else graph
    if fuse:
        work = fuse_residual_norm(work)
    work = tile_attention(work)
    work = inject_prefetch(work) if prefetch else work
    schedule = [Instr('CONFIG_UPDATE', 'fabric', {
        'columns': config.active_columns, 'lanes': config.active_lanes,
        'tile_log2': config.tile_log2, 'mode': config.exec_mode,
        'precision': config.precision,
    })]
    for node in work.nodes:
        schedule.extend(_lower(node, config, graph.attributes))
    schedule.append(Instr('SYNC', 'end', {'nodes': len(work.nodes)}))
    _check_legal(schedule, config)
    return schedule


def _lower(node, config, attrs):
    phase = attrs.get('phase', 'prefill')
    gemm = 'GEMM' if (config.exec_mode == 'gemm' and phase == 'prefill') else 'GEMV'
    if node.op == 'prefetch':
        return [Instr('PREFETCH', node.meta['for'], {'bytes': node.meta['bytes']})]
    if node.op == 'swiglu':
        return [Instr('DMA_LOAD', node.name, {'op': node.op}),
                Instr(gemm, node.name, {'op': node.op, **node.meta}),
                Instr('VECTOR_OP', node.name + '+silu', {'op': 'swiglu', **node.meta}),
                Instr('DMA_STORE', node.name, {'op': node.op})]
    if node.op in ('qkv', 'out_proj', 'lm_head', 'embed'):
        return [Instr('DMA_LOAD', node.name, {'op': node.op}),
                Instr(gemm, node.name, {'op': node.op, **node.meta}),
                Instr('DMA_STORE', node.name, {'op': node.op})]
    if node.op in ('attention', 'gqa', 'mqa'):
        return [Instr('CACHE_READ', node.name, {'op': node.op, 'kv': True}),
                Instr('ATTENTION', node.name, {'op': node.op, **node.meta}),
                Instr('CACHE_WRITE', node.name, {'op': node.op, 'kv_append': phase == 'decode'})]
    if node.op in ('rms_norm', 'layer_norm', 'rope', 'gelu', 'residual', 'argmax'):
        return [Instr('VECTOR_OP', node.name, {'op': node.op, **node.meta})]
    raise ValueError('no lowering for ' + node.op)


def _check_legal(schedule, config):
    if not isinstance(config, FabricConfig):
        raise ValueError('FabricConfig required')
    if not schedule or schedule[0].op != 'CONFIG_UPDATE' or schedule[-1].op != 'SYNC':
        raise ValueError('schedule must begin with CONFIG_UPDATE and end with SYNC')
    outstanding = 0
    for instr in schedule:
        if instr.op == 'PREFETCH':
            outstanding += 1
            if outstanding > config.dma_prefetch + 1:
                raise ValueError('prefetch distance exceeds fabric setting')
        elif instr.op in ('GEMM', 'GEMV', 'ATTENTION', 'VECTOR_OP'):
            outstanding = max(0, outstanding - 1)
    modes = {i.op for i in schedule if i.op in ('GEMM', 'GEMV')}
    if config.exec_mode == 'gemv' and 'GEMM' in modes:
        raise ValueError('GEMV configuration cannot emit GEMM')

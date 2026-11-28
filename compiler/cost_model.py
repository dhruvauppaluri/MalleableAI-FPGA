"""Analytical roofline. Default V2 scheduler cost; not a learned model."""
from .fabric import UNIFIED_FABRIC


def estimate(schedule, config, axi_bytes_per_cycle=64, axi_latency=20):
    compute = 0
    memory = 0
    overlap = 0
    pending_prefetch = 0
    macs_per_cycle = max(1, config.active_columns * config.active_lanes)
    for instr in schedule:
        if instr.op == 'PREFETCH':
            beats = max(1, (int(instr.meta.get('bytes', 1)) + axi_bytes_per_cycle - 1) // axi_bytes_per_cycle)
            pending_prefetch += beats + axi_latency
            memory += beats
        elif instr.op in ('DMA_LOAD', 'DMA_STORE', 'CACHE_READ', 'CACHE_WRITE'):
            memory += axi_latency
        elif instr.op in ('GEMM', 'GEMV'):
            work = max(1, int(instr.meta.get('dim', UNIFIED_FABRIC['vector_lanes'])) ** 2)
            if instr.op == 'GEMV':
                work = max(1, int(instr.meta.get('dim', UNIFIED_FABRIC['vector_lanes'])))
            cycles = max(1, (work + macs_per_cycle - 1) // macs_per_cycle)
            hidden = min(cycles, pending_prefetch)
            overlap += hidden
            compute += cycles
            pending_prefetch = max(0, pending_prefetch - cycles)
        elif instr.op == 'ATTENTION':
            seq = max(1, int(instr.meta.get('seq', 1)))
            tile = max(1, int(instr.meta.get('tile', seq)))
            tiles = max(1, int(instr.meta.get('tiles', (seq + tile - 1) // tile)))
            from verification.integer_ops import dma_overlap
            overlap_run = dma_overlap(tiles, axi_latency, tile, depth=2)
            compute += overlap_run['compute_cycles']
            memory += overlap_run['fill_cycles']
            overlap += overlap_run['overlap_cycles']
        elif instr.op == 'VECTOR_OP':
            compute += 4
        elif instr.op == 'CONFIG_UPDATE':
            compute += 1
    exposed = memory + max(0, compute - overlap)
    return {
        'compute_cycles': compute,
        'memory_cycles': memory,
        'overlap_cycles': overlap,
        'exposed_cycles': exposed,
        'config_overhead': 1,
        'method': 'analytical-roofline-v2',
    }

"""Analytical roofline. Default V2 scheduler cost; not a learned model."""
from .fabric import UNIFIED_FABRIC
from verification.integer_ops import dma_overlap_closed


def estimate(schedule, config, axi_bytes_per_cycle=64, axi_latency=20, tape=None):
    compute = 0
    memory = 0
    overlap = 0
    pending_prefetch = 0
    method = 'analytical-roofline-v2'
    tape_fill = tape_compute = None
    if tape is not None:
        method = 'analytical-tape-overlap-v2'
        model = tape['residual_model']
        tape_fill = max(1, int(model['fill_lat']))
        tape_compute = max(1, int(model['compute_lat']))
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
            fill = tape_fill if tape_fill is not None else axi_latency
            comp = tape_compute if tape_compute is not None else tile
            overlap_run = dma_overlap_closed(tiles, fill, comp, depth=2)
            compute += overlap_run['compute_cycles']
            memory += overlap_run['fill_cycles']
            overlap += overlap_run['overlap_cycles']
        elif instr.op == 'VECTOR_OP':
            compute += 8 if instr.meta.get('op') in ('swiglu', 'gelu', 'rms_norm') else 4
        elif instr.op == 'CONFIG_UPDATE':
            compute += 1
    exposed = memory + max(0, compute - overlap)
    return {
        'compute_cycles': compute,
        'memory_cycles': memory,
        'overlap_cycles': overlap,
        'exposed_cycles': exposed,
        'config_overhead': 1,
        'method': method,
    }

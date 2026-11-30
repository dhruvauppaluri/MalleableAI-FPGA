"""Project DMA ping-pong from frozen Qwen AXI tapes. Does not rerun inference."""
from pathlib import Path
import json

from verification.integer_ops import dma_overlap_closed

_ROOT = Path(__file__).resolve().parents[1]
REPORTS = {
    'qwen3': _ROOT / 'docs/evidence/benchmarks-20261003-complete/'
             'complete-performance-reports-20261003/qwen3-performance.json',
    'qwen35': _ROOT / 'docs/evidence/benchmarks-20261003-complete/'
              'complete-performance-reports-20261003/qwen35-performance.json',
}


def peak_macs_per_cycle(config):
    return max(1, int(config['MCOLS']) * int(config['D']))


def load_report(model):
    path = REPORTS[model]
    return json.loads(path.read_text())


def step_projection(step, config):
    """One RTL step → fill/compute totals from published counters.

    fill_dram_bound: bottleneck heuristic `dram_bound_cycles`.
    fill_residual: observed cycles minus the MAC-throughput floor.
    Neither is board DRAM. Both are frozen-tape derived.
    """
    evidence = step['bottleneck']['evidence']
    peak = peak_macs_per_cycle(config)
    compute = max(1, int(step['useful_macs']) // peak)
    dram_bound = max(1, int(evidence['dram_bound_cycles']))
    observed = int(step['cycles'])
    residual_fill = max(1, observed - compute)
    tiles = max(1, int(evidence.get('dependency_gap_count') or 1))
    return {
        'step': step.get('step'),
        'observed_cycles': observed,
        'compute_floor': compute,
        'dram_bound_cycles': dram_bound,
        'dram_bound_fraction': evidence['dram_bound_fraction'],
        'axi_read_bytes': int(step['axi_read_bytes']),
        'axi_read_bytes_per_cycle': step['axi_read_bytes_per_cycle'],
        'useful_mac_utilization': step['useful_mac_utilization'],
        'tiles': tiles,
        'fill_dram_bound': dram_bound,
        'fill_residual': residual_fill,
        'compute_lat_tile': max(1, compute // tiles),
        'fill_dram_tile': max(1, dram_bound // tiles),
        'fill_residual_tile': max(1, residual_fill // tiles),
    }


def _pair(tiles, fill_lat, compute_lat):
    serial = dma_overlap_closed(tiles, fill_lat, compute_lat, depth=1)
    ping = dma_overlap_closed(tiles, fill_lat, compute_lat, depth=2)
    return {
        'serial_cycles': serial['cycles'],
        'pingpong_cycles': ping['cycles'],
        'overlap_cycles': ping['overlap_cycles'],
        'stall_cycles': ping['stall_cycles'],
        'model_save_fraction': 1.0 - ping['cycles'] / serial['cycles'],
        'fill_lat': fill_lat,
        'compute_lat': compute_lat,
        'tiles': tiles,
    }


def project_run(run):
    config = run['config']
    steps = [step_projection(s, config) for s in run['counters']]
    tiles = steps[0]['tiles']
    fill_d = max(1, sum(s['fill_dram_bound'] for s in steps) // (tiles * len(steps)))
    fill_r = max(1, sum(s['fill_residual'] for s in steps) // (tiles * len(steps)))
    compute = max(1, sum(s['compute_floor'] for s in steps) // (tiles * len(steps)))
    return {
        'model_run_index': run['benchmark_run_index'],
        'personality': run['personality'],
        'workload': run['benchmark_workload'],
        'memory_scenario': run['memory_scenario'],
        'mcols': config['MCOLS'],
        'lanes': config['LANES'],
        'observed_cycles': sum(s['observed_cycles'] for s in steps),
        'axi_read_bytes': sum(s['axi_read_bytes'] for s in steps),
        'mean_util': sum(s['useful_mac_utilization'] for s in steps) / len(steps),
        'mean_dram_bound_fraction': sum(s['dram_bound_fraction'] for s in steps) / len(steps),
        'steps': steps,
        'dram_bound_model': _pair(tiles, fill_d, compute),
        'residual_model': _pair(tiles, fill_r, compute),
        'provenance': (
            'analytical ping-pong projection from frozen 2026-10-03 AXI counters; '
            'not a new RTL tape; not physical DRAM'
        ),
    }


def project_model(model):
    report = load_report(model)
    return {
        'model': model,
        'manifest_id': report.get('manifest_id'),
        'runs': [project_run(run) for run in report['runs']],
        'provenance': report.get('provenance'),
    }

"""Phase 2 AXI/DMA metrics from frozen 2026-10-03 tapes. No inference rerun."""
from .tape_overlap import project_model


def _tokens(run):
    steps = len(run['counters'])
    prompt = run.get('prompt_tokens') or 0
    if isinstance(prompt, list):
        prompt = len(prompt)
    return max(1, int(prompt) + steps)


def step_metrics(step, config, tokens):
    ev = step['bottleneck']['evidence']
    cycles = int(step['cycles'])
    bytes_ = int(step['axi_read_bytes'])
    peak = max(1, int(config['MCOLS']) * int(config['D']))
    compute_floor = max(1, int(step['useful_macs']) // peak)
    dram_bound = int(ev['dram_bound_cycles'])
    starve = max(0, cycles - compute_floor)
    return {
        'cycles': cycles,
        'axi_read_bytes': bytes_,
        'bytes_per_token': bytes_ / tokens,
        'bytes_per_cycle': step['axi_read_bytes_per_cycle'],
        'dram_bound_cycles': dram_bound,
        'dram_bound_fraction': ev['dram_bound_fraction'],
        'dependency_gap_cycles': ev['dependency_gap_cycles'],
        'useful_mac_utilization': step['useful_mac_utilization'],
        'compute_starvation_cycles': starve,
        'compute_starvation_fraction': starve / cycles,
        'physical_external_memory': ev.get('physical_external_memory', 'unavailable'),
    }


def run_metrics(run):
    tokens = _tokens(run)
    steps = [step_metrics(s, run['config'], tokens) for s in run['counters']]
    cycles = sum(s['cycles'] for s in steps)
    bytes_ = sum(s['axi_read_bytes'] for s in steps)
    return {
        'index': run['benchmark_run_index'],
        'personality': run['personality'],
        'workload': run['benchmark_workload'],
        'memory_scenario': run['memory_scenario'],
        'mcols': run['config']['MCOLS'],
        'lanes': run['config']['LANES'],
        'tokens': tokens,
        'cycles': cycles,
        'axi_read_bytes': bytes_,
        'bytes_per_token': bytes_ / tokens,
        'bytes_per_cycle': bytes_ / cycles,
        'mean_util': sum(s['useful_mac_utilization'] for s in steps) / len(steps),
        'mean_dram_bound_fraction': sum(s['dram_bound_fraction'] for s in steps) / len(steps),
        'compute_starvation_fraction': sum(s['compute_starvation_fraction'] for s in steps) / len(steps),
        'provenance': 'frozen 2026-10-03 RTL tape; simulator AXI, not board DRAM',
        'steps': steps,
    }


def model_metrics(model):
    from .tape_overlap import load_report
    report = load_report(model)
    projection = project_model(model)
    metrics = [run_metrics(run) for run in report['runs']]
    by_index = {p['model_run_index']: p for p in projection['runs']}
    for row in metrics:
        proj = by_index[row['index']]
        row['overlap_model_save_residual'] = proj['residual_model']['model_save_fraction']
        row['overlap_model_save_dram_bound'] = proj['dram_bound_model']['model_save_fraction']
        row['pingpong_serial_residual'] = (
            proj['residual_model']['serial_cycles'], proj['residual_model']['pingpong_cycles']
        )
    return {'model': model, 'manifest_id': report.get('manifest_id'), 'runs': metrics}


def bytes_per_token_table():
    out = {}
    for name in ('qwen3', 'qwen35'):
        out[name] = model_metrics(name)
    return out

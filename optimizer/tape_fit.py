"""Fit a host linear cost model on frozen tape cycles. Not an on-chip MLP."""
from compiler.tape_overlap import project_model
from .training import fit_linear, predict_latency


def _features(run):
    stress = 1.0 if run['memory_scenario'] == 'stress' else 0.0
    return {
        'prefill': 1.0, 'm': 1.0, 'k': 128.0, 'n': 128.0, 'hidden': 128.0,
        'intermediate': 128.0, 'heads': 8.0, 'kv_heads': 8.0, 'head_dim': 128.0,
        'context': 128.0, 'batch': 1.0, 'precision_code': 0.0,
        'arithmetic_intensity': 2.0, 'tensor_bytes': 128.0 * 128.0, 'reuse': 1.0,
        'columns': float(run['mcols']), 'lanes': float(run['lanes']),
        'tile_log2': 0.0, 'prefetch': 1.0,
        'axi_latency': 20.0 + 80.0 * stress,
        'axi_bandwidth': 64.0 * (0.5 if stress else 1.0),
    }


def labelled_rows(model='qwen3'):
    projection = project_model(model)
    rows = []
    for run in projection['runs']:
        rows.append({
            'features': _features(run),
            'latency': float(run['observed_cycles']),
            'index': run['model_run_index'],
            'personality': run['personality'],
            'workload': run['workload'],
        })
    return rows


def fit_tape(model='qwen3'):
    rows = labelled_rows(model)
    weights = fit_linear(rows)
    preds = []
    abs_err = []
    for row in rows:
        pred = predict_latency(weights, row['features'])
        preds.append(pred)
        abs_err.append(abs(pred - row['latency']))
    mae = sum(abs_err) / len(abs_err)
    mean = sum(r['latency'] for r in rows) / len(rows)
    baseline_mae = sum(abs(r['latency'] - mean) for r in rows) / len(rows)
    return {
        'model': model,
        'weights': weights,
        'mae': mae,
        'mean_predictor_mae': baseline_mae,
        'beats_mean': mae < baseline_mae,
        'n': len(rows),
        'default_remains_lut': True,
        'provenance': 'fit on frozen 2026-10-03 observed_cycles; not board; not quality held-out',
    }

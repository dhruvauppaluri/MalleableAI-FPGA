"""Host optimizer. RTL remains the cycle-accurate controller."""
from math import isfinite

from compiler.fabric import FabricConfig, UNIFIED_FABRIC, legal_config, profile
from compiler.frontend import from_transformer_spec
from compiler.scheduling import compile_model
from compiler.cost_model import estimate
from .features import extract


def lut_policy(spec, fabric=None):
    fabric = fabric or UNIFIED_FABRIC
    prefill = spec.get('phase', 'prefill') == 'prefill'
    long_ctx = int(spec.get('seq', 1)) >= 1024
    if prefill:
        return FabricConfig(active_columns=fabric['matrix_columns'],
                            active_lanes=fabric['vector_lanes'],
                            tile_log2=3 if long_ctx else 0,
                            exec_mode='gemm')
    return FabricConfig(active_columns=min(2, fabric['matrix_columns']),
                        active_lanes=min(8, fabric['vector_lanes']),
                        tile_log2=3 if long_ctx else 0,
                        exec_mode='gemv')


def candidates(spec):
    rows = [lut_policy(spec)]
    for name in ('compact', 'balanced', 'compute', 'buffered'):
        cfg = profile(name)
        if spec.get('phase') == 'decode':
            cfg = FabricConfig(active_columns=cfg.active_columns, active_lanes=cfg.active_lanes,
                               fifo_depth=cfg.fifo_depth, exec_mode='gemv')
        rows.append(cfg)
    unique = []
    seen = set()
    for cfg in rows:
        if not legal_config(cfg):
            continue
        key = (cfg.active_columns, cfg.active_lanes, cfg.exec_mode, cfg.tile_log2)
        if key not in seen:
            seen.add(key)
            unique.append(cfg)
    return unique


def select_config(spec, predictor=None, hysteresis=None, current=None):
    """Pick the legal config with lowest predicted (or analytical) latency.

    Hysteresis: keep `current` unless the best beats it by `hysteresis` cycles.
    Invalid predictor suggestions are dropped; analytical estimate remains.
    """
    graph = from_transformer_spec(spec)
    ranked = []
    for cfg in candidates(spec):
        schedule = compile_model(graph, cfg)
        analytical = estimate(schedule, cfg)['exposed_cycles']
        predicted = analytical
        if predictor is not None:
            try:
                predicted = float(predictor(extract(spec, cfg)))
                if not isfinite(predicted) or predicted <= 0:
                    predicted = analytical
            except (TypeError, ValueError, OverflowError):
                predicted = analytical
        ranked.append((predicted, analytical, cfg, schedule))
    ranked.sort(key=lambda row: row[0])
    best = ranked[0]
    if current is not None and hysteresis:
        for predicted, analytical, cfg, schedule in ranked:
            if cfg == current:
                if best[0] + hysteresis >= predicted:
                    return {'config': current, 'predicted_latency': predicted,
                            'analytical_latency': analytical, 'kept': True,
                            'schedule': schedule, 'oracle': ranked[0][2]}
                break
    chosen = best[2]
    return {'config': chosen, 'predicted_latency': best[0],
            'analytical_latency': best[1], 'kept': False,
            'schedule': best[3], 'oracle': chosen,
            'regret': 0.0}

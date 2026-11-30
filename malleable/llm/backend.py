"""Whole-program RTL execution with a matching independent ISA checker."""
import hashlib
import json
from pathlib import Path
import time


def diagnose_bottleneck(roofline, useful_mac_utilization, mxu_gaps, cycles):
    """Classify only measured simulation dimensions; keep all raw evidence visible.

    The thresholds are deliberately conservative heuristics, not claims about
    physical FPGA or external-memory behavior.
    """
    dram_bound_cycles = int(roofline.get('bound', 0))
    dram_fraction = float(roofline.get('efficiency', 0.0))
    mac_util = float(useful_mac_utilization)
    gaps = mxu_gaps.get('gaps', [])
    dependency_gap_cycles = sum(max(0, int(end)-int(start)) for start,end,*_ in gaps)
    dependency_fraction = dependency_gap_cycles/max(1,int(cycles))
    gap_summaries = []
    for row in gaps:
        start, end, *rest = row
        gap_summaries.append({
            'start_cycle': int(start), 'end_cycle': int(end),
            'length_cycles': max(0, int(end)-int(start)),
            'dependency_pc': int(rest[0]) if rest else None,
        })
    largest_gaps = sorted(gap_summaries,
        key=lambda gap:gap['length_cycles'], reverse=True)[:5]
    signals = {
        'simulated_axi_memory': dram_fraction >= 0.90,
        'compute': mac_util >= 0.70,
        'dependency_or_controller': dependency_fraction >= 0.20,
    }
    active = [name for name, present in signals.items() if present]
    if len(active) > 1:
        classification = 'mixed'
    elif active:
        classification = active[0].replace('_', '-') + '-limited'
    else:
        classification = 'uncertain'
    return {
        'classification': classification,
        'signals': signals,
        'evidence': {
            'dram_bound_cycles': dram_bound_cycles,
            'dram_bound_fraction': dram_fraction,
            'useful_mac_utilization': mac_util,
            'dependency_gap_cycles': dependency_gap_cycles,
            'dependency_gap_fraction': dependency_fraction,
            'prologue_cycles': int(mxu_gaps.get('prologue', 0)),
            'epilogue_cycles': int(mxu_gaps.get('epilogue', 0)),
            'dependency_gap_count': len(gaps),
            'largest_dependency_gaps': largest_gaps,
            'physical_external_memory': 'unavailable',
        },
        'method': 'conservative-simulation-heuristic-v1',
        'provenance': 'rtl-trace-derived',
    }


class FabricBackend:
    """Compile a transformer spec onto the V2 fabric. Not OpenTPU rtlsim."""

    def __init__(self, spec, workload, root, emit=lambda *_: None):
        from compiler.frontend import from_transformer_spec
        from compiler.scheduling import compile_model
        from compiler.cost_model import estimate
        from compiler.codegen import emit as emit_isa
        from .records import PERSONALITIES
        self.workload = workload
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.emit = emit
        self.uarch = PERSONALITIES[workload.personality].uarch
        cfg = PERSONALITIES[workload.personality].fabric_profile()
        if spec.get('phase') == 'decode':
            from compiler.fabric import FabricConfig
            cfg = FabricConfig(active_columns=cfg.active_columns, active_lanes=cfg.active_lanes,
                               fifo_depth=cfg.fifo_depth, exec_mode='gemv')
        emit('phase', {'phase': 'compiling', 'backend': 'v2-fabric'})
        started = time.monotonic()
        graph = from_transformer_spec(spec)
        self.schedule = compile_model(graph, cfg)
        self.cost = estimate(self.schedule, cfg)
        self.program = emit_isa(self.schedule, cfg)
        blob = json.dumps(self.program, sort_keys=True).encode()
        self.build_id = hashlib.sha256(blob).hexdigest()
        self.compilation_seconds = time.monotonic() - started
        (self.root / 'program.json').write_text(json.dumps(self.program, indent=2, sort_keys=True))
        (self.root / 'cost.json').write_text(json.dumps(self.cost, indent=2, sort_keys=True))
        emit('build', {'host_seconds': self.compilation_seconds, 'build_id': self.build_id})

    def stats_row(self):
        return {
            'validation': 'v2-fabric-legal-schedule',
            'cycles': int(self.cost['exposed_cycles']),
            'overlap_cycles': int(self.cost['overlap_cycles']),
            'method': self.cost['method'],
            'build_id': self.build_id,
            'memory_model': 'analytical-v2-not-opentpu-axi',
        }


def CheckedRtlBackend(*args, **kwargs):
    from .retired import refuse
    refuse('OpenTPU CheckedRtlBackend')

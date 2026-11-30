"""Phase 11: eight architecture rows. Frozen tapes + analytical projections."""
from .tape_metrics import model_metrics
from .tape_overlap import project_model
from .frontend import from_transformer_spec
from .scheduling import compile_model
from .cost_model import estimate
from .fabric import FabricConfig
from optimizer.tape_fit import fit_tape
from optimizer.advanced import speculative_justified


def _spec():
    return dict(family='llama', n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
                head_dim=16, d_ff=128, vocab=256, seq=128, batch=1, phase='prefill')


def eight_rows(model='qwen3'):
    metrics = {r['index']: r for r in model_metrics(model)['runs']}
    proj = {r['model_run_index']: r for r in project_model(model)['runs']}
    spec = _spec()
    unified = compile_model(from_transformer_spec(spec), FabricConfig())
    unified_cost = estimate(unified, FabricConfig())
    ping = compile_model(from_transformer_spec(spec), FabricConfig())
    ping_cost = estimate(ping, FabricConfig(), tape=proj[0])
    fit = fit_tape(model)
    stress = metrics[8]
    spec_gate = speculative_justified(stress)

    def tape_row(index, name):
        m = metrics[index]
        return {
            'architecture': name,
            'cycles': m['cycles'],
            'bytes_per_token': m['bytes_per_token'],
            'util': m['mean_util'],
            'dram_bound_fraction': m['mean_dram_bound_fraction'],
            'overlap_model_save': m['overlap_model_save_residual'],
            'provenance': m['provenance'],
        }

    return [
        tape_row(0, 'v1-compact-int8'),
        tape_row(1, 'v1-balanced-int8'),
        tape_row(2, 'v1-compute-int8'),
        tape_row(3, 'v1-buffered-int8'),
        tape_row(8, 'v1-balanced-axi-stress'),
        {
            'architecture': 'v2-unified-analytical',
            'cycles': unified_cost['exposed_cycles'],
            'bytes_per_token': None,
            'util': None,
            'dram_bound_fraction': None,
            'overlap_model_save': None,
            'provenance': unified_cost['method'] + '; not a Qwen RTL tape',
        },
        {
            'architecture': 'v2-unified-tape-overlap',
            'cycles': ping_cost['exposed_cycles'],
            'bytes_per_token': None,
            'util': None,
            'dram_bound_fraction': None,
            'overlap_model_save': proj[0]['residual_model']['model_save_fraction'],
            'provenance': ping_cost['method'] + '; labels from frozen compact short-a',
        },
        {
            'architecture': 'v2-linear-tape-fit',
            'cycles': None,
            'mae': fit['mae'],
            'beats_mean': fit['beats_mean'],
            'default_scheduler': 'lut',
            'speculative_decode': spec_gate['enable'],
            'provenance': fit['provenance'],
        },
    ]

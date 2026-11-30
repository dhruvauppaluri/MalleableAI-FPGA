"""Phase 9 gates. Speculative decode stays off until compute, not memory, dominates."""


def speculative_justified(run_metrics_row):
    """Memory-bound frozen tapes do not justify speculative decode RTL."""
    dram = float(run_metrics_row.get('mean_dram_bound_fraction') or 0)
    util = float(run_metrics_row.get('mean_util') or 0)
    reasons = []
    if dram >= 0.3:
        reasons.append('dram_bound_fraction {:.3f} >= 0.30'.format(dram))
    if util <= 0.5:
        reasons.append('useful_mac_utilization {:.3f} <= 0.50'.format(util))
    return {
        'enable': False,
        'justified': False,
        'reasons': reasons or ['no tape evidence that decode branching is first-order'],
        'policy': 'keep deterministic decode; do not emit SPECULATE/VERIFY',
    }

def extract(spec, config, hardware=None):
    hardware = hardware or {}
    d = int(spec['d_model'])
    seq = int(spec['seq'])
    phase = spec.get('phase', 'prefill')
    bytes_w = d * d
    flops = (2 * d * d * seq) if phase == 'prefill' else (2 * d * d)
    return {
        'op': 'transformer_layer',
        'prefill': 1.0 if phase == 'prefill' else 0.0,
        'm': float(seq if phase == 'prefill' else 1),
        'k': float(d),
        'n': float(d),
        'hidden': float(d),
        'intermediate': float(spec.get('d_ff', d)),
        'heads': float(spec['n_heads']),
        'kv_heads': float(spec['n_kv_heads']),
        'head_dim': float(spec['head_dim']),
        'context': float(seq),
        'batch': float(spec.get('batch', 1)),
        'precision_code': {'int8': 0.0, 'int4': 1.0, 'fp4': 2.0}[config.precision],
        'arithmetic_intensity': flops / max(1.0, bytes_w),
        'tensor_bytes': float(bytes_w),
        'reuse': float(seq if phase == 'prefill' else 1),
        'columns': float(config.active_columns),
        'lanes': float(config.active_lanes),
        'tile_log2': float(config.tile_log2),
        'prefetch': float(config.dma_prefetch),
        'axi_latency': float(hardware.get('axi_latency', 20)),
        'axi_bandwidth': float(hardware.get('axi_bytes_per_cycle', 64)),
    }


ORDER = ('prefill', 'm', 'k', 'n', 'hidden', 'intermediate', 'heads', 'kv_heads',
         'head_dim', 'context', 'batch', 'precision_code', 'arithmetic_intensity',
         'tensor_bytes', 'reuse', 'columns', 'lanes', 'tile_log2', 'prefetch',
         'axi_latency', 'axi_bandwidth')


def vector(features):
    return [1.0] + [float(features[k]) for k in ORDER]


def decoder_decision_features(run, step, columns):
    """Only quantities known before dispatching a decoder position."""
    width = run['width']
    return (width / 16, run['kv_heads'] / 4, (step + 1) / 16,
            float(step < run['prompt_length']), columns / 8,
            (width / 16) ** 2 / columns)


def decoder_observation(token):
    """The last retired position's counters, suitable for the next decision."""
    if token is None:
        return (0.0, 0.0, 0.0, 0.0)
    cycles = max(1, token['cycles'])
    return (token['axi_stalls'] / cycles, token['read_bytes'] / (4 * cycles),
            token['overlap'] / cycles, cycles / 4096)

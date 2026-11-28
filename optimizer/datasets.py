import hashlib
import json
import time


def record(spec, config, hardware, cost, source_commit, seed, accuracy=None):
    payload = {
        'schema_version': 1,
        'spec': dict(spec),
        'config': {k: getattr(config, k) for k in
                   ('active_columns', 'active_lanes', 'fifo_depth', 'tile_log2',
                    'exec_mode', 'precision', 'dma_prefetch', 'axi_burst')},
        'hardware': dict(hardware or {}),
        'cost': dict(cost),
        'accuracy': accuracy,
        'source_commit': source_commit,
        'seed': seed,
        'created_unix': int(time.time()),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    payload['id'] = hashlib.sha256(blob.encode()).hexdigest()
    return payload

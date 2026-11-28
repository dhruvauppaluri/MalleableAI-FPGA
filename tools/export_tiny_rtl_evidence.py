"""Durable compile evidence for a synthetic Qwen-shaped spec. Not OpenTPU."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from llm_fixture import save
from malleable.llm.backend import FabricBackend
from malleable.llm.records import PERSONALITIES, GenerationWorkload
from malleable.llm.models import inspect, transformer_spec_from_config
from malleable.store import Store


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    a = p.parse_args()
    root = Path(a.output).resolve()
    if root.exists():
        raise ValueError('choose a new evidence directory; historical evidence is immutable')
    root.mkdir(parents=True)
    save(root / 'model')
    info = inspect(root / 'model', 128)
    spec = transformer_spec_from_config(info['config'], 128, 'prefill')
    workload = GenerationWorkload('synthetic fabric compile', context=128, seed=9)
    backend = FabricBackend(spec, workload, root / 'traces')
    result = {
        'backend': 'v2-fabric',
        'validation': backend.stats_row()['validation'],
        'build_id': backend.build_id,
        'cost': backend.cost,
        'base_model_id': info['base_model_id'],
        'personality': workload.personality,
        'uarch': PERSONALITIES[workload.personality].uarch,
    }
    (root / 'tiny-release.json').write_text(json.dumps(result, indent=2, sort_keys=True))
    store = Store(root / 'research')
    try:
        store.save('llm-model', info)
        store.save('v2-fabric-compile', result)
    finally:
        store.close()
    print(json.dumps({'ok': True, 'build_id': backend.build_id}))


if __name__ == '__main__':
    main()

"""ADR-0013 host pilots, with a disjoint calibration and confirmation split."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM

from compiler.scaled_integer import Q, ScaledIntegerDecoder, divide_round, q16_array
from malleable.llm.quality import MIN_RELEASE_TARGETS, gate
from sim.native_projection import native_projection
from sim.qwen_checkpoint import load_qwen
from sim.qwen_quality import digest, measure


def block_round(x, bits, width):
    # Dequantized integer representation. Distributing the integer step
    # inside the product is exact since no rounding occurs until reduction.
    limit = (1 << (bits - 1)) - 1
    blocks = x.reshape(-1, width)
    step = np.maximum(1, (np.abs(blocks).max(axis=1, keepdims=True) + limit - 1) // limit)
    packed = np.sign(blocks) * ((np.abs(blocks) + step // 2) // step)
    return q16_array((packed * step).reshape(x.shape))


class Pilot(ScaledIntegerDecoder):
    def attention(self, query, keys, values):
        layer = self.attention_layer
        if layer in self.fallback or not self.factors:
            return super().attention(query, keys, values)
        q = block_round(query, 16, len(query)) if 'A3' in self.factors else query
        k = block_round(keys, 16, 64) if 'A1' in self.factors else keys
        v = block_round(values, 8, len(query)) if 'A2' in self.factors else values
        result = self.online(q, k, v) if 'A4' in self.factors else super().attention(q, k, v)
        if self.calibrating:
            reference = super().attention(query, keys, values).astype(np.float64)
            self.errors[layer] += (np.sum((result - reference)**2), np.sum(reference**2))
        return result

    def online(self, q, k, v):
        scores = divide_round(k.astype(object) @ q, Q)
        scores = divide_round(scores.astype(object) * self.attention_scale, 1 << 30)
        peak = int(scores[0])
        mass = 0
        acc = np.zeros(len(q), dtype=object)
        for score, row in zip(scores, v, strict=True):
            new = max(peak, int(score))
            if new > peak:
                factor = int(self.exponential[min(4096, (new - peak + 128) // 256)])
                mass = (mass * factor + (1 << 29)) >> 30
                acc = divide_round(acc * factor, 1 << 30).astype(object)
            probability = int(self.exponential[min(4096, (new - int(score) + 128) // 256)])
            acc += row.astype(object) * probability
            mass += probability
            peak = new
        return q16_array(divide_round(acc, mass))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('--validation', action='store_true',
                        help='require full-size splits and stop on a failing Q16 baseline')
    args = parser.parse_args()
    folder, root = args.directory, args.checkpoint
    manifest = folder / 'pilot.sha256'
    splits = {}
    hashes = {}
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    for line in manifest.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        path = folder / Path(filename).name
        if path.stem in hashes or digest(path) != expected or expected in hashes.values():
            raise ValueError('split hash mismatch or duplicate')
        hashes[path.stem] = expected
        splits[path.stem] = [tokenizer.encode(x, add_special_tokens=False).ids
                             for x in path.read_text().splitlines() if x.strip()]
    if set(splits) != {'factors', 'fallback-calibration', 'fallback-validation'}:
        raise ValueError('expected factors, calibration and fallback validation')
    for docs in splits.values():
        if not docs or any(len(doc) < 2 for doc in docs):
            raise ValueError('empty evaluation document')
        if args.validation and sum(len(doc) - 1 for doc in docs) < MIN_RELEASE_TARGETS:
            raise ValueError('undersized validation split')
    if len(set(sum([list(map(tuple, docs)) for docs in splits.values()], []))) != sum(map(len, splits.values())):
        raise ValueError('overlapping documents')
    out = folder / 'ablations.jsonl'
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    checkpoint = {f: digest(root / f) for f in ('model.safetensors', 'config.json', 'tokenizer.json')}
    sources = {p: digest(Path(p)) for p in ('compiler/scaled_integer.py', 'sim/qwen_ablations.py',
               'sim/qwen_quality.py', 'sim/qwen_checkpoint.py', 'sim/qwen_dot.cpp', 'sim/native_projection.py',
               'malleable/llm/quality.py', 'docs/adr/0013-experimental-kv-precision-ablations.md')}
    run_metadata = dict(native_sha256=digest(args.native), torch=torch.__version__,
                        transformers=transformers.__version__, tokenizers=tokenizers.__version__,
                        numpy=np.__version__, validation=args.validation, residual_projection=True)
    # Reserve the output before scoring. Concurrent launches must fail closed.
    out.touch(exist_ok=False)
    fp = Qwen3ForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.float32,
                                          attn_implementation='eager').eval()
    expected = {}
    for key, docs in splits.items():
        if key == 'fallback-validation':
            continue
        expected[key] = []
        for ids in docs:
            logits = fp(torch.tensor([ids[:-1]]), use_cache=False).logits[0].numpy()
            expected[key].extend(measure(row, t) for row, t in zip(logits, ids[1:], strict=True))
    del fp, logits
    gc.collect()
    spec, weights = load_qwen(root, 28, max(len(s) for docs in splits.values() for s in docs))
    model = Pilot(dict(spec, residual_projection=True), weights)
    del weights
    model.native_projection = native_projection(args.native)
    model.errors = np.zeros((28, 2))
    model.fallback = []

    def run(key, label, factors):
        model.factors = factors
        model.calibrating = key == 'fallback-calibration'
        actual = []
        for ids in splits[key]:
            model.cache = [([], []) for _ in range(28)]
            model.position = 0
            for token, target in zip(ids[:-1], ids[1:], strict=True):
                actual.append(measure(model.step(token)[0] / Q, target))
        n = len(actual)
        matches = sum(a[0] == b[0] for a, b in zip(expected[key], actual, strict=True))
        base, cand = [float(np.mean([item[1] for item in group])) for group in (expected[key], actual)]
        record = dict(**run_metadata, label=label, factors=factors, fallback=model.fallback, targets=n, matches=matches,
                      float_nll=base, q16_nll=cand, split=key, split_sha256=hashes[key], sources=sources,
                      checkpoint=checkpoint, manifest_sha256=digest(manifest), seq_read_beats=None,
                      **gate(base, cand, matches / n))
        if model.calibrating:
            record['layer_relative_l2'] = np.sqrt(model.errors[:, 0] / np.maximum(model.errors[:, 1], 1)).tolist()
        with out.open('a') as f:
            f.write(json.dumps(record) + '\n')
        print(label, matches, n, record['passed'], flush=True)
        return record

    baseline = run('factors', 'Q16', [])
    if args.validation and not baseline['passed']:
        raise SystemExit('Q16 baseline failed, stopping before ablations')
    passed = [x for x in ('A1', 'A2', 'A3', 'A4') if run('factors', x, [x])['passed']]
    run('factors', 'C1', passed)
    cal = run('fallback-calibration', 'C2-calibration', passed)
    # Predetermined 1% per-layer context error budget. No validation tuning.
    model.fallback = [i for i, error in enumerate(cal['layer_relative_l2']) if error > .01]
    fp = Qwen3ForCausalLM.from_pretrained(root, local_files_only=True, dtype=torch.float32,
                                          attn_implementation='eager').eval()
    expected['fallback-validation'] = []
    for ids in splits['fallback-validation']:
        logits = fp(torch.tensor([ids[:-1]]), use_cache=False).logits[0].numpy()
        expected['fallback-validation'].extend(measure(row, t) for row, t in zip(logits, ids[1:], strict=True))
    del fp, logits
    run('fallback-validation', 'C2', passed)


if __name__ == '__main__':
    main()

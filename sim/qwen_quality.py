"""Evaluate a new local text split, one document per line, with teacher forcing."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer

from compiler.scaled_integer import Q, ScaledIntegerDecoder
from malleable.llm.quality import gate
from sim.qwen_checkpoint import load_qwen


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def measure(logits, target):
    values = np.asarray(logits, dtype=np.float64)
    peak = values.max()
    return int(values.argmax()), float(peak + np.log(np.exp(values - peak).sum()) - values[target])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('split', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--native', type=Path)
    parser.add_argument('--corrected', action='store_true')
    args = parser.parse_args()
    if digest(args.split) != args.sha256 or args.output.exists():
        parser.error('split hash mismatch or existing result')
    path = args.checkpoint
    torch.set_num_threads(4)
    tokenizer = Tokenizer.from_file(str(path / 'tokenizer.json'))
    docs = [tokenizer.encode(line, add_special_tokens=False).ids
            for line in args.split.read_text().splitlines() if line.strip()]
    if not docs or any(not 2 <= len(ids) <= 4097 for ids in docs):
        parser.error('each document requires 2 to 4097 tokens')
    hashes = {name: digest(path / name) for name in ('config.json', 'model.safetensors', 'tokenizer.json')}
    sources = {name: digest(Path(name)) for name in ('compiler/scaled_integer.py', 'sim/qwen_checkpoint.py',
                                                     'sim/qwen_quality.py', 'malleable/llm/quality.py')}
    model = transformers.Qwen3ForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation='eager').eval()
    reference = []
    for ids in docs:
        logits = model(torch.tensor([ids[:-1]]), use_cache=False).logits[0].numpy()
        reference.extend(measure(row, token) for row, token in zip(logits, ids[1:], strict=True))
    del model, logits
    gc.collect()
    spec, weights = load_qwen(path, 28, max(map(len, docs)) - 1)
    spec['residual_projection'] = args.corrected
    scaled = ScaledIntegerDecoder(spec, weights)
    if args.native:
        from sim.native_projection import native_projection
        scaled.native_projection = native_projection(args.native)
        sources.update({name: digest(Path(name)) for name in ('sim/native_projection.py', 'sim/qwen_dot.cpp')})
        sources['native_binary'] = digest(args.native)
    del weights
    candidate = []
    for ids in docs:
        scaled.cache = [([], []) for _ in range(spec['n_layers'])]
        scaled.position = 0
        for token, target in zip(ids[:-1], ids[1:], strict=True):
            logits, _ = scaled.step(token)
            candidate.append(measure(logits / Q, target))
        print('scored', len(candidate), 'targets', flush=True)
    matches = sum(a[0] == b[0] for a, b in zip(reference, candidate, strict=True))
    fp, q16 = [float(np.mean([row[1] for row in data])) for data in (reference, candidate)]
    result = dict(residual_projection=args.corrected, split_sha256=args.sha256, checkpoint=hashes, sources=sources,
                  torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
                  documents=len(docs), targets=len(reference), matches=matches, float_nll=fp, q16_nll=q16,
                  **gate(fp, q16, matches / len(reference)))
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(result)


if __name__ == '__main__':
    main()

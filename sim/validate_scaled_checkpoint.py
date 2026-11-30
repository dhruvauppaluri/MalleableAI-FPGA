"""Evaluate the scaled Q16 decoder on frozen Stories260K acceptance inputs."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from compiler.scaled_integer import Q, ScaledIntegerDecoder
from malleable.llm.quality import gate
from sim.validate_v2_checkpoint import (
    CALIBRATION, CHECKPOINT_SHA, EVALUATION, SCALED_DIAGNOSTIC, TOKENIZER_SHA,
    load_checkpoint,
)
from sim.validate_v2_numerics import FloatDecoder, nll


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'docs/v2/evidence/scaled-acceptance/inputs.json'
INPUTS_SHA = '5c523a812768a661b9f9fba3aecde407e90d1a7b07706ceea165da7646ad97ef'

# The wrapper exposes the upstream model's initialization and cleanup to ctypes.
C_WRAPPER = """
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#define TESTING
#include "run.c"

Transformer* reference_create(char* checkpoint) {
    Transformer* model = malloc(sizeof(*model));
    if (!model) return NULL;
    build_transformer(model, checkpoint);
    return model;
}

void reference_destroy(Transformer* model) {
    free_transformer(model);
    free(model);
}
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class UpstreamDecoder:
    def __init__(self, library, checkpoint, vocab):
        self.library = library
        self.model = library.reference_create(os.fsencode(checkpoint))
        if not self.model:
            raise MemoryError('could not allocate upstream reference')
        self.vocab = vocab

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.library.reference_destroy(self.model)

    def logits(self, token, position):
        values = self.library.forward(self.model, token, position)
        return np.ctypeslib.as_array(values, shape=(self.vocab,)).copy()


def build_upstream(directory, source, expected_sha, compiler):
    source_bytes = source.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != expected_sha:
        raise ValueError('independent C source does not match the pinned version')
    (directory / 'run.c').write_bytes(source_bytes)
    wrapper = directory / 'reference.c'
    wrapper.write_text(C_WRAPPER, encoding='utf-8')
    shared = directory / 'reference.so'
    subprocess.run([compiler, '-std=c11', '-O2', '-ffp-contract=off', '-fPIC',
                    '-shared', str(wrapper), '-lm', '-o', str(shared)], check=True)
    library = ctypes.CDLL(str(shared))
    library.reference_create.argtypes = [ctypes.c_char_p]
    library.reference_create.restype = ctypes.c_void_p
    library.reference_destroy.argtypes = [ctypes.c_void_p]
    library.reference_destroy.restype = None
    library.forward.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    library.forward.restype = ctypes.POINTER(ctypes.c_float)
    return library


def read_inputs(tokenizer, spec):
    if digest(INPUTS) != INPUTS_SHA:
        raise ValueError('frozen acceptance manifest checksum mismatch')
    manifest = json.loads(INPUTS.read_text(encoding='utf-8'))
    if manifest['checkpoint_sha256'] != CHECKPOINT_SHA:
        raise ValueError('expected the pinned Stories260K checkpoint')
    if manifest['tokenizer_sha256'] != TOKENIZER_SHA:
        raise ValueError('expected the pinned Stories260K tokenizer')
    calibration = json.dumps(CALIBRATION, separators=(',', ':')).encode()
    if hashlib.sha256(calibration).hexdigest() != manifest['calibration_sha256']:
        raise ValueError('calibration input differs from frozen development lineage')

    path = INPUTS.parent / manifest['corpus_file']
    if digest(path) != manifest['corpus_sha256']:
        raise ValueError('acceptance text checksum mismatch')
    documents = path.read_text(encoding='utf-8').splitlines()
    histories = [tokenizer.encode(document, add_bos=True) for document in documents]
    development = {tuple(tokenizer.encode(document, add_bos=True))
                   for document in (*CALIBRATION, *EVALUATION, *SCALED_DIAGNOSTIC)}
    histories_set = {tuple(row) for row in histories}
    if len(histories_set) != len(histories) or histories_set & development:
        raise ValueError('acceptance contains duplicate documents or known development histories')
    counts = [len(ids) - 1 for ids in histories]
    if (counts != manifest['target_count_by_document'] or
            sum(counts) < manifest['teacher_forced_gate']['minimum_targets'] or
            not all(1 <= count <= spec['seq'] for count in counts)):
        raise ValueError('token counts differ from the frozen acceptance protocol')
    return manifest, histories


def relative_l2(error, reference, axis=None):
    return np.linalg.norm(error, axis=axis) / np.maximum(
        np.linalg.norm(reference, axis=axis), np.finfo(float).tiny)


def tensor_error(candidate, reference):
    error = candidate - reference
    return {
        'mae': float(np.abs(error).mean()),
        'max_absolute_error': float(np.abs(error).max()),
        'relative_l2': float(relative_l2(error, reference)),
        'max_position_relative_l2': float(relative_l2(error, reference, axis=-1).max()),
    }


def compare_upstream(fp, upstream, manifest):
    error = tensor_error(upstream, fp)
    agreement = int(np.count_nonzero(fp.argmax(axis=1) == upstream.argmax(axis=1)))
    limits = manifest['independent_reference']
    return {
        **error,
        'matching_top_tokens': agreement,
        'positions': len(fp),
        'passed': (agreement == len(fp) and
                   error['max_absolute_error'] <= limits['max_absolute_logit_error'] and
                   error['max_position_relative_l2'] <= limits['max_relative_l2_error']),
    }


def compare_quality(fp, candidate, targets):
    reference_nll = float(np.mean([nll(logits, token) for logits, token in zip(fp, targets)]))
    candidate_nll = float(np.mean([nll(logits, token) for logits, token in zip(candidate, targets)]))
    matches = int(np.count_nonzero(fp.argmax(axis=1) == candidate.argmax(axis=1)))
    return {
        **gate(reference_nll, candidate_nll, matches / len(targets)),
        'targets': len(targets),
        'matching_top_tokens': matches,
        'reference_nll': reference_nll,
        'candidate_nll': candidate_nll,
        'reference_perplexity': float(np.exp(reference_nll)),
        'candidate_perplexity': float(np.exp(candidate_nll)),
    }


def rollout(decoder, prompt, steps):
    for token in prompt:
        logits, _ = decoder.step(token)
    generated = [int(np.argmax(logits))]
    for _ in range(steps - 1):
        logits, _ = decoder.step(generated[-1])
        generated.append(int(np.argmax(logits)))
    return generated


def acceptance(spec, weights, histories, manifest, c_library, checkpoint):
    fp_rows, int_rows, upstream_rows, fp_layers, int_layers, targets = [], [], [], [], [], []
    documents, greedy = [], []
    for index, ids in enumerate(histories):
        fp = FloatDecoder(spec, weights)
        integer = ScaledIntegerDecoder(spec, weights)
        start = len(targets)
        with UpstreamDecoder(c_library, checkpoint, spec['vocab']) as upstream:
            for position, (token, target) in enumerate(zip(ids, ids[1:])):
                fp_logit, fp_layer = fp.step(token)
                int_logit, int_layer = integer.step(token)
                fp_rows.append(fp_logit)
                int_rows.append(int_logit / Q)
                upstream_rows.append(upstream.logits(token, position))
                fp_layers.append(fp_layer)
                int_layers.append(np.asarray(int_layer) / Q)
                targets.append(target)
        section = slice(start, len(targets))
        documents.append({
            'document': index + 1,
            **compare_quality(np.asarray(fp_rows[section]), np.asarray(int_rows[section]),
                              targets[section]),
        })

        prompt = ids[:manifest['greedy_prompt_tokens_excluding_bos'] + 1]
        steps = manifest['greedy_generated_tokens']
        fp_output = rollout(FloatDecoder(spec, weights), prompt, steps)
        int_output = rollout(ScaledIntegerDecoder(spec, weights), prompt, steps)
        first = next((i for i, pair in enumerate(zip(fp_output, int_output))
                      if pair[0] != pair[1]), None)
        greedy.append({
            'document': index + 1, 'prompt_ids': prompt,
            'floating_ids': fp_output, 'scaled_ids': int_output,
            'first_divergence_zero_based': first,
        })

    fp, integer = np.asarray(fp_rows), np.asarray(int_rows)
    upstream = compare_upstream(fp, np.asarray(upstream_rows), manifest)
    quality = compare_quality(fp, integer, targets)
    fp_layers = np.asarray(fp_layers)
    int_layers = np.asarray(int_layers)
    return {
        'passed': upstream['passed'] and quality['passed'],
        'independent_floating_reference': upstream,
        'scaled_integer_quality': quality,
        'scaled_integer_logit_error': tensor_error(integer, fp),
        'scaled_integer_layer_error': [
            {'layer': layer, **tensor_error(int_layers[:, layer], fp_layers[:, layer])}
            for layer in range(spec['n_layers'])
        ],
        'per_document_quality': documents,
        'greedy_exact_sequences': sum(row['first_divergence_zero_based'] is None for row in greedy),
        'greedy_rollouts': greedy,
    }


def check_reference(spec, weights, tokenizer, manifest, c_library, checkpoint):
    fp_rows, upstream_rows = [], []
    for document in CALIBRATION:
        ids = tokenizer.encode(document, add_bos=True)
        fp = FloatDecoder(spec, weights)
        with UpstreamDecoder(c_library, checkpoint, spec['vocab']) as upstream:
            for position, token in enumerate(ids[:-1]):
                fp_rows.append(fp.step(token)[0])
                upstream_rows.append(upstream.logits(token, position))
    return compare_upstream(np.asarray(fp_rows), np.asarray(upstream_rows), manifest)


def main():
    import sentencepiece

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('--upstream-source', required=True, type=Path,
                        help='pinned unmodified llama2.c run.c, see inputs.json')
    parser.add_argument('--cc', default='cc')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference-calibration-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; use a new path to preserve prior results')
    if digest(args.tokenizer) != TOKENIZER_SHA:
        parser.error('expected the pinned Stories260K tokenizer')
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(args.tokenizer))
    spec, weights = load_checkpoint(args.checkpoint)
    manifest, histories = read_inputs(tokenizer, spec)
    source_paths = ('compiler/scaled_integer.py', 'malleable/llm/quality.py',
                    'sim/validate_scaled_checkpoint.py', 'sim/validate_v2_checkpoint.py',
                    'sim/validate_v2_numerics.py')
    report = {
        'inputs_manifest_sha256': INPUTS_SHA,
        'acceptance_corpus_sha256': manifest['corpus_sha256'],
        'checkpoint_sha256': CHECKPOINT_SHA,
        'tokenizer_sha256': TOKENIZER_SHA,
        'source_sha256': {path: digest(ROOT / path) for path in source_paths},
        'sentencepiece_version': sentencepiece.__version__,
        'numpy_version': np.__version__,
        'c_compiler': subprocess.check_output([args.cc, '--version'], text=True).splitlines()[0],
        'independent_reference_source': manifest['independent_reference'],
        'split': 'calibration-reference-only' if args.reference_calibration_only else 'scaled-acceptance',
        'spec': spec,
    }
    with tempfile.TemporaryDirectory(prefix='stories260k-llama2c-') as tempdir:
        library = build_upstream(Path(tempdir), args.upstream_source,
                                 manifest['independent_reference']['sha256'], args.cc)
        if args.reference_calibration_only:
            report.update(check_reference(spec, weights, tokenizer, manifest, library, args.checkpoint))
        else:
            report.update(acceptance(spec, weights, histories, manifest, library, args.checkpoint))

    if report['source_sha256'] != {path: digest(ROOT / path) for path in source_paths}:
        raise RuntimeError('evaluation source changed while the runner was active')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f"{report['split']}: {'PASS' if report['passed'] else 'FAIL'} ({args.output})")
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

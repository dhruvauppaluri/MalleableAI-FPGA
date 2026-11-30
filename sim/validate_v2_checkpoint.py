"""Evaluate the V2 integer contract on the pinned pretrained Stories260K model."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from malleable.llm.fabric_execute import FabricEngine
from malleable.llm.quality import gate
from sim.validate_v2_numerics import FloatDecoder, nll


CHECKPOINT_SHA = 'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696'
TOKENIZER_SHA = 'dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5'
CALIBRATION = (
    'Mia tied a green ribbon around the little box. She put it beside the door.',
    'A small dog followed the bread cart until it reached the square.',
    'Pip drew a picture of a yellow boat and gave it to his aunt.',
)
EVALUATION = (
    'The wind shook the pear tree. Nora caught a leaf and kept it inside her book.',
    'Ben put a wooden spoon in his pocket. He was going to make soup for the birds.',
    'The little goat found a red sock on the hill. It carried the sock back to the farm.',
    'There was a blue kite under the bench. Sam asked his sister to help him fly it.',
    'Ivy heard a bell by the gate. Her friend had arrived with a basket of peaches.',
    'Jon put a cup of water on the step. A thirsty cat came to drink after lunch.',
)


SCALED_DIAGNOSTIC = (
    'Ella found a smooth shell by the pond. She showed it to her little brother.',
    'The fox watched the snow fall on the barn. It went inside to keep warm.',
    'Max filled a jar with sand. He added a tiny stone that looked like a star.',
    'The girl made a hat from a paper bag. Her rabbit tried to chew the brim.',
    'A bird landed on the fence at dawn. Lily opened the window to hear it sing.',
    'The puppy rolled its ball beneath the bed. It waited for Kim to get it back.',
)


def load_checkpoint(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKPOINT_SHA:
        raise ValueError('expected the pinned Stories260K binary')
    dim, hidden, layers, heads, kv_heads, vocab, context = struct.unpack_from('<7i', raw)
    head_dim = dim // heads
    spec = dict(family='llama', d_model=dim, n_layers=layers, n_heads=heads,
                n_kv_heads=kv_heads, head_dim=head_dim, d_ff=hidden, vocab=abs(vocab),
                seq=context, batch=1, phase='decode', rope_theta=10000.0, rms_norm_eps=1e-5)
    data = np.frombuffer(raw, dtype='<f4', offset=28)
    offset = 0

    def take(*shape):
        nonlocal offset
        size = int(np.prod(shape))
        value = data[offset:offset+size].reshape(shape)
        offset += size
        return value

    weights = {'model.embed_tokens.weight': take(abs(vocab), dim)}
    kv = head_dim * kv_heads
    tensors = (
        ('input_layernorm.weight', (dim,)),
        ('self_attn.q_proj.weight', (dim, dim)),
        ('self_attn.k_proj.weight', (kv, dim)),
        ('self_attn.v_proj.weight', (kv, dim)),
        ('self_attn.o_proj.weight', (dim, dim)),
        ('post_attention_layernorm.weight', (dim,)),
        ('mlp.gate_proj.weight', (hidden, dim)),
        ('mlp.down_proj.weight', (dim, hidden)),
        ('mlp.up_proj.weight', (hidden, dim)),
    )
    for name, shape in tensors:
        for i, values in enumerate(take(layers, *shape)):
            weights[f'model.layers.{i}.{name}'] = values
    weights['model.norm.weight'] = take(dim)
    take(context, head_dim // 2)
    take(context, head_dim // 2)
    weights['lm_head.weight'] = weights['model.embed_tokens.weight'] if vocab > 0 else take(-vocab, dim)
    if offset != data.size:
        raise ValueError('unexpected trailing data in the checkpoint')
    return spec, weights


def weight_only(weights):
    result = {}
    for name, tensor in weights.items():
        if tensor.ndim == 2:
            scale = np.maximum(np.abs(tensor).max(axis=1, keepdims=True), 1e-12) / 127
            tensor = np.clip(np.rint(tensor / scale), -127, 127) * scale
        result[name] = tensor
    return result


class ScaledMatvecDecoder(FloatDecoder):
    """Diagnostic INT8 matvecs with scale-aware floating-point vector math."""

    def __init__(self, spec, weights):
        super().__init__(spec, weight_only(weights))
        self.quantized = {}
        for name, weight in weights.items():
            if weight.ndim != 2 or name == 'model.embed_tokens.weight':
                continue
            scale = np.maximum(np.abs(weight).max(axis=1), 1e-12) / 127
            self.quantized[name] = (np.rint(weight / scale[:, None]).astype(np.int32),
                                    scale.astype(np.float64))

    def project(self, name, value):
        value = np.asarray(value)
        weight, row_scale = self.quantized[name]
        scale = max(1e-12, float(np.abs(value).max())) / 127
        packed = np.rint(value / scale).astype(np.int32)
        return (weight @ packed) * row_scale * scale


def collect(spec, weights, tokenizer, documents, *, scaled_matvec=False):
    quantized_weights = weight_only(weights)
    for document in documents:
        ids = tokenizer.encode(document, add_bos=True)
        floating = FloatDecoder(spec, weights)
        integer = FabricEngine(spec, weights)
        mixed = (ScaledMatvecDecoder(spec, weights) if scaled_matvec
                 else FloatDecoder(spec, quantized_weights))
        for token, target in zip(ids, ids[1:]):
            yield (floating.step(token)[0], np.asarray(integer.step(token)),
                   mixed.step(token)[0], target)


def metrics(rows, candidate, scale=1.0):
    reference = float(np.mean([nll(row[0], row[3]) for row in rows]))
    observed = float(np.mean([nll(row[candidate] * scale, row[3]) for row in rows]))
    agreement = float(np.mean([np.argmax(row[0]) == np.argmax(row[candidate]) for row in rows]))
    return {**gate(reference, observed, agreement),
            'reference_perplexity': float(np.exp(reference)),
            'candidate_perplexity': float(np.exp(observed)),
            'logit_mae': float(np.mean([np.abs(row[0] - row[candidate] * scale) for row in rows]))}


def main():
    import sentencepiece

    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('--require-pass', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('build/stories260k_quality.json'))
    args = parser.parse_args()
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError('expected the pinned Stories260K tokenizer')
    spec, weights = load_checkpoint(args.checkpoint)
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(args.tokenizer))
    calibration = list(collect(spec, weights, tokenizer, CALIBRATION))
    # Fit the logit temperature on calibration only. Ranking is unchanged.
    scale = float(min(np.geomspace(1e-9, 0.01, 61),
                      key=lambda value: sum(nll(row[1] * value, row[3]) for row in calibration)))
    evaluation = list(collect(spec, weights, tokenizer, EVALUATION))
    scaled = list(collect(spec, weights, tokenizer, SCALED_DIAGNOSTIC, scaled_matvec=True))
    result = {
        'checkpoint_sha256': CHECKPOINT_SHA, 'tokenizer_sha256': TOKENIZER_SHA,
        'spec': spec, 'calibration_positions': len(calibration), 'evaluation_positions': len(evaluation),
        'integer_logit_scale': scale, 'v2_integer_host_contract': metrics(evaluation, 1, scale),
        'int8_weights_fp_activations_diagnostic': metrics(evaluation, 2),
        'scaled_matvec_evaluation_positions': len(scaled),
        'scaled_int8_matvec_fp_vector_diagnostic': metrics(scaled, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    if args.require_pass and not result['v2_integer_host_contract']['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

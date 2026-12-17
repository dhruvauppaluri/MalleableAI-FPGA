"""Replay integer prefixes through float suffixes at the first development token."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM

from compiler.scaled_integer import Q, ScaledIntegerDecoder
from sim.qwen_checkpoint import load_qwen
from sim.qwen_trace import TEXT


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    token = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json')).encode(TEXT).ids[0]
    integer = ScaledIntegerDecoder(*load_qwen(args.checkpoint, 28, 1))
    predicted, layers = integer.step(token)
    embedding = integer.trace['embedding']
    normalized = integer.trace['model.norm.weight']
    trace = integer.trace
    del integer
    model = Qwen3ForCausalLM.from_pretrained(args.checkpoint, local_files_only=True,
                                             dtype=torch.float32, attn_implementation='eager').eval()

    # One row remains float throughout. Each other row switches exactly once
    # from a saved Q16 state to the remaining float layers.
    def replace(row, value):
        def hook(module, inputs, output):
            output[row, 0] = torch.as_tensor(value / Q, dtype=output.dtype)
        return hook

    model.model.embed_tokens.register_forward_hook(replace(1, embedding))
    for i, value in enumerate(layers):
        model.model.layers[i].register_forward_hook(replace(i + 2, value))
    model.model.norm.register_forward_hook(replace(len(layers) + 2, normalized))
    # At the first position softmax has just one entry. This lets us
    # isolate the V path and MLP without perturbing the attention logits.
    names = ['float', 'embedding'] + [f'layer_{i}' for i in range(len(layers))] + ['norm']
    for i in (2, 27):
        prefix = f'model.layers.{i}.'
        layer = model.model.layers[i]
        for site in ('input_layernorm', 'self_attn.v_proj', 'self_attn.o_proj',
                     'attention_residual', 'post_attention_layernorm', 'mlp.gate_proj',
                     'mlp.up_proj', 'swiglu', 'mlp.down_proj'):
            row = len(names)
            names.append(prefix + site)
            # All these rows start the layer from the same integer prefix.
            model.model.layers[i - 1].register_forward_hook(replace(row, layers[i - 1]))
            if site == 'attention_residual':
                # Recreate the rounded residual by replacing O's contribution.
                layer.self_attn.o_proj.register_forward_hook(
                    replace(row, trace[prefix + site] - layers[i - 1]))
            elif site == 'swiglu':
                def prehook(module, inputs, row=row, value=trace[prefix + site]):
                    inputs[0][row, 0] = torch.as_tensor(value / Q, dtype=inputs[0].dtype)
                layer.mlp.down_proj.register_forward_pre_hook(prehook)
            else:
                layer.get_submodule(site).register_forward_hook(
                    replace(row, trace[prefix + site + '.weight']))
    logits = model(torch.full((len(names), 1), token), use_cache=False).logits[:, 0]
    fp, q16 = int(logits[0].argmax()), int(predicted.argmax())
    probes = [dict(through=name, winner=int(row.argmax()), margin=float(row[fp] - row[q16]))
              for name, row in zip(names, logits, strict=True)]
    probes.append(dict(through='lm_head', winner=q16, margin=float(predicted[fp] - predicted[q16]) / Q))
    args.output.write_text(json.dumps(dict(token=token, probes=probes), indent=2) + '\n')


if __name__ == '__main__':
    main()

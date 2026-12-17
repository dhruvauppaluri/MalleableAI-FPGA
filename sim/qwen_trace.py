"""Localize divergence on development text without reading the frozen evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM

from compiler.scaled_integer import Q, ScaledIntegerDecoder
from sim.qwen_checkpoint import load_qwen

TEXT = "After the rain stopped, the mechanic opened the garage and checked the pressure in each tire. The front left wheel was"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ids = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json')).encode(TEXT).ids
    model = Qwen3ForCausalLM.from_pretrained(args.checkpoint, local_files_only=True,
                                             dtype=torch.float32, attn_implementation='eager').eval()
    reference = {}

    def capture(name, before=False, permute=False):
        def save(module, inputs, output):
            data = inputs[0] if before else output
            data = data.reshape(len(ids), -1).numpy()
            if permute:
                data = data.reshape(len(ids), -1, 2, 64).swapaxes(2, 3).reshape(len(ids), -1)
            reference[name] = data.copy()
        return save

    for index, layer in enumerate(model.model.layers):
        prefix = f'model.layers.{index}.'
        for name, module in layer.named_modules():
            if name in ('input_layernorm', 'post_attention_layernorm') or name.endswith('_proj'):
                module.register_forward_hook(capture(prefix + name + '.weight',
                                                     permute=name.endswith(('q_proj', 'k_proj'))))
        layer.self_attn.o_proj.register_forward_hook(capture(prefix + 'attention_context', before=True))
        layer.post_attention_layernorm.register_forward_hook(capture(prefix + 'attention_residual', before=True))
        layer.mlp.down_proj.register_forward_hook(capture(prefix + 'swiglu', before=True))
        layer.register_forward_hook(capture(prefix + 'output'))
    fp = model(torch.tensor([ids]), use_cache=False).logits[0].numpy()
    del model
    spec, weights = load_qwen(args.checkpoint, 28, len(ids))
    integer = ScaledIntegerDecoder(spec, weights)
    del weights
    traces = []
    for position, token in enumerate(ids):
        logits, _ = integer.step(token)
        errors = {}
        for name, value in integer.trace.items():
            if name in reference:
                target = reference[name][position].astype(np.float64)
                errors[name] = float(np.linalg.norm(value / Q - target) / max(1e-12, np.linalg.norm(target)))
        best = int(fp[position].argmax())
        selected = int(logits.argmax())
        traces.append(dict(position=position, fp=best, scaled=selected,
                           float_margin=float(fp[position, best] - fp[position, selected]),
                           first_above_10pct=next((k for k, v in errors.items() if v > 0.1), None),
                           layer_output_errors=[errors[f'model.layers.{i}.output'] for i in range(28)]))
        if best != selected:
            traces[-1]['site_errors'] = errors
            break
    args.output.write_text(json.dumps(dict(text=TEXT, traces=traces), indent=2) + '\n')


if __name__ == '__main__':
    main()

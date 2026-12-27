"""States of a Qwen3 checkpoint along saved texts, for training guessers and fitting the head's basis.

  python -m optimizer.serving.states CHECKPOINT TEXTS.json OUT [--middle 21]

Writes OUT.npy, the normalized final state that picked each output token, and OUT-<n>.npy, the state
after layer n scaled to unit RMS. Both are half precision, one row a token, in the order of the texts.
"""
import argparse
import json
import time

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint')
    parser.add_argument('texts')
    parser.add_argument('out')
    parser.add_argument('--middle', type=int, default=21)
    parser.add_argument('--batch', type=int, default=2)
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float16).to(device).eval()
    kept = {}
    model.model.layers[args.middle - 1].register_forward_hook(
        lambda module, inputs, output: kept.update(state=output[0] if isinstance(output, tuple) else output))
    rows = json.load(open(args.texts))
    lengths = [len(row['output']) for row in rows]
    at = np.r_[0, np.cumsum(lengths)]
    shape = (int(at[-1]), model.config.hidden_size)
    final, middle = (np.lib.format.open_memmap(name, 'w+', np.float16, shape) for name in (f'{args.out}.npy', f'{args.out}-{args.middle}.npy'))
    order, same, start = sorted(range(len(rows)), key=lambda i: len(rows[i]['prompt']) + lengths[i]), 0, time.time()
    for first in range(0, len(order), args.batch):
        part = order[first:first + args.batch]
        texts = [rows[i]['prompt'] + rows[i]['output'] for i in part]
        tokens = torch.zeros(len(part), max(map(len, texts)), dtype=torch.long)
        mask = torch.zeros_like(tokens)
        for k, text in enumerate(texts):
            tokens[k, :len(text)], mask[k, :len(text)] = torch.tensor(text), 1
        with torch.no_grad():
            last = model.model(input_ids=tokens.to(device), attention_mask=mask.to(device)).last_hidden_state
        inner = kept['state'].float()
        inner = inner / inner.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
        for k, i in enumerate(part):
            span = slice(len(rows[i]['prompt']) - 1, len(texts[k]) - 1)
            final[at[i]:at[i + 1]] = last[k, span].float().cpu().numpy()
            middle[at[i]:at[i + 1]] = inner[k, span].cpu().numpy()
            same += int(((last[k, span] @ model.lm_head.weight.T).argmax(-1).cpu() == torch.tensor(rows[i]['output'])).sum())
        if first // args.batch % 200 == 0:
            torch.mps.empty_cache() if device == 'mps' else None
            print(first, 'of', len(rows), round(time.time() - start), 's', flush=True)
    print(len(rows), 'texts,', shape[0], 'tokens, picked again: %.4f' % (same / shape[0]))


if __name__ == '__main__':
    main()

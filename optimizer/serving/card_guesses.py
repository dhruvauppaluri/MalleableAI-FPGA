"""Guesses of a trained small model for a text the integer reference decoded.

  python -m optimizer.serving.card_guesses REF.npz OUT.json --checkpoint DIR --draft DIR [--bar B] [--match M]

The input is what the accelerator has after each step: its own final hidden state and the token it
picked (tools/f2/text_run.py reference). Where the model's confidence is below the bar, a copied
guess is used if at least `match` tokens before it match, else the model's guess all the same:
a second position costs almost nothing when a weight pass serves both (ADR-0020).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from optimizer.serving.draft import Guesser
from optimizer.serving.draft_train import SHAPES
from optimizer.serving.guess import LONGEST


def copied(known):
    """The token after the latest earlier occurrence of the longest suffix, and its length."""
    for length in range(min(LONGEST, len(known) - 1), 0, -1):
        tail = known[-length:]
        for at in range(len(known) - length - 1, -1, -1):
            if known[at:at + length] == tail:
                return known[at + length], length
    return None, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--draft', type=Path, required=True)
    parser.add_argument('--bar', type=float, default=0.6)
    parser.add_argument('--match', type=int, default=2)
    args = parser.parse_args()
    with safe_open(next(args.checkpoint.glob('*.safetensors')), 'pt') as file:
        embedding = file.get_tensor('model.embed_tokens.weight').float()
    embedding = embedding / embedding.std()
    data = np.load(args.reference)
    prompt, picked = data['prompt'].tolist(), data['picked'].tolist()
    text, start, steps = prompt + picked[len(prompt) - 1:], len(prompt), len(picked) - len(prompt)
    hidden = torch.from_numpy(data['hidden'][start - 1:start - 1 + steps].astype(np.float32) / 65536)
    copies = [copied(text[:start + t + 1]) for t in range(steps)]
    out = {'copy': [token for token, _ in copies]}
    for path in sorted(args.draft.glob('*-0.pt')):
        saved = torch.load(path, weights_only=True)
        net = Guesser(saved['kind'], embedding[saved['short']], *SHAPES[saved['kind']])
        net.load_state_dict(saved['state'])
        with torch.no_grad():
            sure, best = net.eval()(hidden[None] / saved['scale'], embedding[text[start:start + steps]][None]).softmax(-1).max(-1)
        out[path.stem] = [token if float(sure[0, t]) < args.bar and length >= args.match else int(saved['short'][int(best[0, t])])
                          for t, (token, length) in enumerate(copies)]
    truth = text[start + 1:]
    print(args.reference.stem, {name: round(np.mean([a == b for a, b in zip(row, truth)]), 3) for name, row in out.items()})
    args.output.write_text(json.dumps(out))


if __name__ == '__main__':
    main()

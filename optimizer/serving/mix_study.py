"""When should a guess copied from the text replace the network's? (validation texts only)

  python -m optimizer.serving.mix_study --texts ... --states ... --checkpoint DIR --model MODEL.pt [--words 4096]

Rules, all known before the guess is used:
  network    never
  match M    the last M tokens or more also came before the copied one
  score D    (long M D: only with M matching tokens or more) the source whose guesses were right more often in this text so far, each right or wrong
             weighing D times the next one's; both start even, and the network wins ties
"""
import argparse
import glob

import numpy as np
import torch
from safetensors import safe_open

from optimizer.serving.draft_train import Data, is_validation, read
from optimizer.serving.guess import guesses
from optimizer.serving.short_study import VARIANTS, HardwareGuesser


def follow(net, copy, length, rule, value):
    """Tokens and steps of one text. net[t], copy[t]: whether the guess after output t was right."""
    steps, t, scores = 0, 0, np.array([0.5, 0.5])
    while t < len(net):
        known = length[t] >= (value[0] if rule == 'long' else 1)
        value_of = value[1] if rule == 'long' else value
        use = known and (length[t] >= value if rule == 'match' else scores[1] > scores[0] if rule in ('score', 'long') else False)
        right = copy[t] if use else net[t]
        if rule in ('score', 'long') and known:    # compared only where both had a guess
            scores = value_of * scores + (1 - value_of) * np.array([net[t], copy[t]])
        t += 1 + int(right)
        steps += 1
    return len(net), steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--texts', nargs='+', required=True)
    parser.add_argument('--states', nargs='+', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--words', type=int, default=4096)
    args = parser.parse_args()
    with safe_open(glob.glob(args.checkpoint + '/*.safetensors')[0], 'pt') as f:
        embedding = f.get_tensor('model.embed_tokens.weight').float()
    embedding = embedding / embedding.std()
    rows, hidden = read(args.texts, args.states)
    valid = [i for i, r in enumerate(rows) if is_validation(r['source'])]
    saved = torch.load(args.model, weights_only=True)
    net = HardwareGuesser(embedding[saved['words']], **VARIANTS[saved['variant']])
    net.load_state_dict(saved['state'])
    net.eval()
    data = Data(rows, hidden, embedding, saved['words'], saved['scale'], 'cpu')
    texts = []
    with torch.no_grad():
        for i in valid:
            h, e, y = data.batch([i])
            right = (net(h, e)[0, :, :args.words].argmax(-1) == y[0]).numpy()
            copied = guesses(rows[i]['prompt'], rows[i]['output'])[:len(right)]
            texts.append((rows[i]['task'], right, copied[:, 0] > 0, copied[:, 1]))
    tasks = sorted({t[0] for t in texts})
    print(f'{"tokens a step":14}{"all":>8}' + ''.join(f'{t[:13]:>14}' for t in tasks))
    for rule, values in (('network', [0]), ('match', [2, 3, 4, 6, 8, 12]), ('score', [0.7, 0.8, 0.9]), ('long', [(m, d) for m in (2, 3, 4) for d in (0.6, 0.7, 0.8)])):
        for value in values:
            each = [(t[0], *follow(*t[1:], rule, value)) for t in texts]
            rate = [sum(n for k, n, _ in each if k in part) / sum(s for k, _, s in each if k in part) for part in [tasks, *[[t] for t in tasks]]]
            print(f'{rule + " " + str(value):14}{rate[0]:8.3f}' + ''.join(f'{r:14.3f}' for r in rate[1:]), flush=True)


if __name__ == '__main__':
    main()

"""What the third position lane should carry: the guess after the guess, or the first guesser's second choice.

  python -m optimizer.serving.third_lane --data STEM... --checkpoint DIR --first MODEL.pt --second MODEL.pt... 

With p the first guess's probability, q that of the guess after it and r that of the second choice, a step gains
p (1 + q) or p + r tokens on average, so the lane looks ahead when p q > r. The chip has scores, not probabilities:
`lead` takes q as one half and looks ahead when the best word leads the second by ln 2, which needs only the first
guesser. The report walks over held-out texts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from optimizer.serving.ahead_train import STATES, Second, first_vector
from optimizer.serving.guesser_export import file_with
from optimizer.serving.stream_train import Guesser, Texts


def steps(one, two, other, ahead, starts, ends):
    """Tokens a step when position i looks ahead (ahead[i]) or else holds the second choice."""
    count = tokens = 0
    for a, b in zip(starts, ends):
        i = a
        while i < b:
            gain = 1 + int(one[i] or (not ahead[i] and other[i])) + int(one[i] and ahead[i] and two[i])
            count, tokens, i = count + 1, tokens + min(gain, b - i), i + gain
    return tokens / count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', nargs='+', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--second', type=Path, nargs='+', required=True)
    parser.add_argument('--words', type=int, default=8192)
    parser.add_argument('--positions', type=int, default=20_000)
    args = parser.parse_args()
    with safe_open(file_with(args.checkpoint), 'pt') as file:
        embedding = file.get_tensor('model.embed_tokens.weight').float()
    embedding = (embedding / embedding.std()).cuda()
    saved = torch.load(args.first, weights_only=True)
    scale, table = saved['scale'], embedding[saved['words']][:args.words]
    first = Guesser(saved.get('blocks', 1)).cuda().eval()
    first.load_state_dict(saved['state'])
    place = torch.full((len(embedding),), -1, device='cuda')
    place[torch.tensor(saved['words'], device='cuda')] = torch.arange(len(saved['words']), device='cuda')
    nets = {}
    for path in args.second:
        found = torch.load(path, weights_only=True)
        nets[path.stem] = net = Second(found['memory']).cuda().eval()
        net.load_state_dict(found['state'])
    rows, counts = {name: {} for name in nets}, {}
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for part in map(Texts, args.data):
            ends = np.flatnonzero(part.last) + 1
            for a, b in zip(np.r_[0, ends[:-1]], ends):
                kind = str(part.kind[a])
                if not part.valid[a] or b - a < 4 or counts.get(kind, 0) >= args.positions:
                    continue
                counts[kind] = counts.get(kind, 0) + int(b - a)
                t = torch.from_numpy(np.array(part.token[a:b])).cuda()
                h, m = (torch.from_numpy(np.array(x[a:b])).cuda().float() for x in (part.final, part.middle))
                h, e = h / scale, embedding[t]
                z = first_vector(first, h, e, m)
                chance, best = first.scale.mul(first.out(z) @ table.T).float().softmax(-1).topk(2, -1)
                y1, y2 = place[torch.cat([t[1:], t[:1] * 0])], place[torch.cat([t[2:], t[:2] * 0])]
                # The chip only knows its own guess, not whether it is right.
                guess = embedding[torch.tensor(saved['words'], device='cuda')[best[:, 0]]]
                for name, net in nets.items():
                    s = None
                    if net.write is not None:
                        pole, state, states = torch.sigmoid(net.pole.float()), torch.zeros(STATES, device='cuda'), []
                        for row in net.notes(h, e).float():
                            state = pole * state + (1 - pole) * row
                            states.append(state)
                        s = torch.stack(states)
                    q, two = (net(h, m, guess, z, s) @ table.T).float().softmax(-1).max(-1)
                    one, other, two = best[:, 0] == y1, best[:, 1] == y1, two == y2
                    one[-1] = other[-1] = False
                    two[-2:] = False
                    ahead = chance[:, 0] * q > chance[:, 1]
                    rows[name].setdefault(kind, []).append(torch.stack([one, two, other, ahead, chance[:, 0] > 2 * chance[:, 1]]).cpu().numpy())
    for name, kinds in rows.items():
        report = {}
        for kind, parts in kinds.items():
            one, two, other, ahead, lead = np.concatenate(parts, 1)
            ends = np.cumsum([part.shape[1] for part in parts])
            spans = np.r_[0, ends[:-1]], ends
            nothing = np.zeros_like(two)
            report[kind] = [steps(one, nothing, nothing, ahead, *spans), steps(one, two, other, ahead | True, *spans), steps(one, two, other, ahead & False, *spans),
                            steps(one, two, other, ahead, *spans), steps(one, two, other, one, *spans), steps(one, two, other, lead, *spans), float(ahead.mean())]
        for group in ('old', 'new', 'own'):
            values = np.mean([value for kind, value in report.items() if kind.startswith(group)], 0)
            print(f'{name:14s}{group}  two lanes {values[0]:.3f}  look ahead {values[1]/values[0]-1:+.1%}  second choice {values[2]/values[0]-1:+.1%}  '
                  f'likelier of the two {values[3]/values[0]-1:+.1%}  lead {values[5]/values[0]-1:+.1%}  '
                  f'perfect pick {values[4]/values[0]-1:+.1%}  (ahead {values[6]:.0%} of steps)', flush=True)


if __name__ == '__main__':
    main()

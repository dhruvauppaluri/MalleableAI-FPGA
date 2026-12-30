"""Guess two tokens ahead: is a third position lane worth it, and does a state-space memory help there?

  python -m optimizer.serving.ahead_train --data STEM... --checkpoint DIR --first MODEL.pt --out MODEL.pt [--memory ssm] [--steps 12000]

``--first`` is a trained guesser (stream_train.py) and stays as it is. It names the token after the picked one. The network trained here names
the token after that, from the same states, the first guess, and the first guesser's own last vector. The model has read neither guess, which
is where a memory could pay. ``--memory ssm`` adds a diagonal state-space memory with an input gate, over all earlier positions; the gated part
then gives up as many weights as the memory has. Every loss position has its own past, so both kinds draw equally varied batches.

The report walks over whole held-out texts as the accelerator would and gives tokens a step: with one guess (two lanes), with a guess of a guess
(three lanes), and with the first guesser's second choice in the third lane instead.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from optimizer.serving.guesser_export import file_with
from optimizer.serving.stream_train import WIDTH, Guesser, Texts

STATES = 256
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


class Second(nn.Module):
    """x = N(A h + C m + B e + P z); y = x + D(silu(G x + R s) * U x). s sums a^age (W u) sigmoid(V u) over past positions, u = (h, e)."""

    def __init__(self, memory, drop=0.05):
        super().__init__()
        def linear(a=WIDTH, b=WIDTH):
            return nn.Linear(a, b, bias=False)
        self.hidden, self.middle, self.token, self.guess, self.out = (linear() for _ in range(5))
        inner = WIDTH - (round((4 * WIDTH + 1) * STATES / (3 * WIDTH + STATES)) if memory else 0)       # as many weights as W, V, R and a
        self.gate, self.up, self.down = linear(WIDTH, inner), linear(WIDTH, inner), linear(inner, WIDTH)
        self.first, self.last = nn.RMSNorm(WIDTH), nn.RMSNorm(WIDTH)
        self.write = self.open = self.read = None
        if memory:
            self.write, self.open, self.read = linear(2 * WIDTH, STATES), linear(2 * WIDTH, STATES), linear(STATES, inner)
            self.pole = nn.Parameter(torch.linspace(-2.0, 5.0, STATES))
        self.drop, self.scale = nn.Dropout(drop), nn.Parameter(torch.tensor(1.0))

    def notes(self, h, e):
        u = torch.cat([h, e], -1)
        return self.write(u) * torch.sigmoid(self.open(u))

    def forward(self, h, m, e, z, s=None):
        x = self.first(self.hidden(h) + self.middle(m) + self.token(e) + self.guess(z))
        gate = self.gate(x) if s is None else self.gate(x) + self.read(s)
        return self.scale * self.out(self.last(x + self.drop(self.down(nn.functional.silu(gate) * self.up(x)))))


def first_vector(net, h, e, m):
    """The first guesser's last normalised vector; its scores are ``scale * table @ out(vector)``."""
    x = net.first(net.hidden(h) + net.token(e) + net.middle(m))
    x = x + net.down(nn.functional.silu(net.gate(x)) * net.up(x))
    for block in net.more:
        u = block['norm'](x)
        x = x + block['down'](nn.functional.silu(block['gate'](u)) * block['up'](u))
    return net.last(x)


def walk(one, two, other, starts, ends):
    """Tokens a step over whole texts: one guess; a guess of the guess; the second choice in the third lane."""
    out = []
    for third in (None, 'chain', 'choice'):
        steps = tokens = 0
        for a, b in zip(starts, ends):
            i = a
            while i < b:
                gain = 1
                if one[i]:
                    gain += 1 + (third == 'chain' and two[i])
                elif third == 'choice' and other[i]:
                    gain += 1
                steps, tokens, i = steps + 1, tokens + min(gain, b - i), i + gain
        out.append(tokens / steps)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', nargs='+', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--memory', choices=('ssm',))
    parser.add_argument('--seconds', type=float, default=900)
    parser.add_argument('--steps', type=int, help='train for this many steps instead of --seconds: a memory makes a step slower')
    parser.add_argument('--words', type=int, default=8192)
    parser.add_argument('--runs', type=int, default=512, help='runs of neighbouring positions in a batch')
    parser.add_argument('--window', type=int, default=96, help='positions of past a memory sees in training')
    parser.add_argument('--picks', type=int, default=8, help='loss positions a run')
    parser.add_argument('--buffer', type=int, default=700_000)
    parser.add_argument('--refresh', type=int, default=2, help='pieces of 4,096 positions replaced every ten steps')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--start', type=Path, help='train on from this second guesser, made for the same --first')
    parser.add_argument('--rate', type=float, default=1e-3)
    parser.add_argument('--pause', type=float, default=0, help='seconds of rest after a step, for a computer in use')
    args = parser.parse_args()
    texts = [Texts(stem) for stem in args.data]
    with safe_open(file_with(args.checkpoint), 'pt') as file:
        embedding = file.get_tensor('model.embed_tokens.weight').float()
    deviation = float(embedding.std())
    embedding = (embedding / deviation).to(DEVICE)
    saved = torch.load(args.first, weights_only=True)
    ranked, scale = saved['words'], saved['scale']
    first = Guesser(saved.get('blocks', 1)).to(DEVICE).eval().requires_grad_(False)
    first.load_state_dict(saved['state'])
    table = embedding[ranked]
    place = torch.full((len(embedding),), -1, device=DEVICE)
    place[torch.tensor(ranked, device=DEVICE)] = torch.arange(len(ranked), device=DEVICE)
    torch.manual_seed(args.seed)
    draw, net = np.random.default_rng(args.seed), Second(args.memory).to(DEVICE)
    if args.start:
        net.load_state_dict(torch.load(args.start, weights_only=True)['state'])
    print(args.memory, sum(p.numel() for p in net.parameters()), 'weights', flush=True)

    size, piece = args.buffer // 4096 * 4096, 4096
    keep = [torch.zeros(size, WIDTH, dtype=torch.float16, device=DEVICE) for _ in range(2)]
    token, text = torch.zeros(size, dtype=torch.long, device=DEVICE), torch.full((size,), -1, device=DEVICE)
    usable = torch.zeros(size, dtype=torch.bool, device=DEVICE)
    share = np.array([len(part.token) for part in texts], float)
    share /= share.sum()
    names = [np.cumsum(np.r_[0, part.last[:-1]]) for part in texts]
    serial = [0]

    def fill(slot):
        part = draw.choice(len(texts), p=share)
        source = texts[part]
        a = int(draw.integers(0, len(source.token) - piece))
        at = slice(slot * piece, (slot + 1) * piece)
        for target, value in ((keep[0], source.final), (keep[1], source.middle), (token, source.token)):
            target[at] = torch.from_numpy(np.array(value[a:a + piece])).to(DEVICE)
        name = names[part][a:a + piece]
        good = ~source.valid[a:a + piece]
        good[:-2] &= name[:-2] == name[2:]              # both guesses lie inside the text
        good[-2:] = False
        text[at] = torch.from_numpy(name).to(DEVICE) + serial[0]
        usable[at] = torch.from_numpy(good).to(DEVICE)
        serial[0] += 10_000_000

    slots = size // piece
    for slot in range(slots):
        fill(slot)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05, fused=DEVICE != 'cpu')
    age = torch.arange(args.window, device=DEVICE)

    def batch():
        run = torch.randint(0, slots, (args.runs,), device=DEVICE) * piece + torch.randint(0, piece - args.window - 1, (args.runs,), device=DEVICE)
        index = (run[:, None] + torch.randint(args.window // 3, args.window, (args.runs, args.picks), device=DEVICE))
        return run, index

    start, step, shown = time.time(), 0, 0
    while (done := step / args.steps if args.steps else (time.time() - start) / args.seconds) < 1:
        for group in optimizer.param_groups:
            group['lr'] = args.rate * min(1, (step + 1) / 200) * (1 - 0.98 * done)
        run, index = batch()
        with torch.no_grad():
            h, m, e = keep[0][index].float() / scale, keep[1][index].float(), embedding[token[index]]
            target = (keep[0][index + 2].float() * deviation @ table.T).softmax(-1)
            good = usable[index]
        with torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE != 'mps'):
            with torch.no_grad():
                z = first_vector(first, h, e, m)
            s = None
            if args.memory:
                past = run[:, None] + age
                note = net.notes(keep[0][past].float() / scale, embedding[token[past]])                # run, age, state
                distance = index[:, :, None] - past[:, None]
                seen = (distance >= 0) & (text[past][:, None] == text[index][:, :, None])
                weight = torch.exp(nn.functional.logsigmoid(net.pole.float())[None] * age[:, None]) * (1 - torch.sigmoid(net.pole.float()))
                s = torch.einsum('rpl,rplk,rlk->rpk', seen.float(), weight[distance.clamp(0)], note.float())
            scores = net(h, m, embedding[token[index + 1]], z, s) @ table.T
        loss = (nn.functional.cross_entropy(scores.float().flatten(0, 1), target.flatten(0, 1), reduction='none') * good.flatten()).sum() / good.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        step += 1
        if args.pause:
            float(loss.detach())
            time.sleep(args.pause)
        if step % 10 == 0:
            for _ in range(args.refresh):
                fill(int(draw.integers(slots)))
        if done * 5 >= shown + 1:
            shown += 1
            print(round(time.time() - start), 's', step, 'steps', round(float(loss.detach()), 3), 'loss', flush=True)

    net.eval()
    found, arrays = {}, {}
    with torch.no_grad(), torch.autocast(DEVICE, torch.bfloat16, enabled=DEVICE != 'mps'):
        pole = torch.sigmoid(net.pole.float()) if args.memory else None
        for part in texts:
            ends = np.flatnonzero(part.last) + 1
            begins = np.r_[0, ends[:-1]]
            for a, b in zip(begins, ends):
                if not part.valid[a] or b - a < 4:
                    continue
                kind = str(part.kind[a])
                if found.get(kind, [0])[0] >= 40_000:
                    continue
                t = torch.from_numpy(np.array(part.token[a:b])).to(DEVICE)
                h, m = (torch.from_numpy(np.array(x[a:b])).to(DEVICE).float() for x in (part.final, part.middle))
                h, e = h / scale, embedding[t]
                z = first_vector(first, h, e, m)
                best = (first.out(z) @ table[:args.words].T).topk(2, -1).indices
                y1, y2 = place[torch.cat([t[1:], t[:1] * 0])], place[torch.cat([t[2:], t[:2] * 0])]
                s = None
                if args.memory:
                    note, state, states = net.notes(h, e).float(), torch.zeros(STATES, device=DEVICE), []
                    for row in note:
                        state = pole * state + (1 - pole) * row
                        states.append(state)
                    s = torch.stack(states)
                two = (net(h, m, embedding[torch.cat([t[1:], t[:1]])], z, s) @ table[:args.words].T).argmax(-1) == y2
                one, other = best[:, 0] == y1, best[:, 1] == y1
                one[-1] = other[-1] = False
                two[-2:] = False
                entry = found.setdefault(kind, [0, []])
                entry[0] += int(b - a)
                entry[1].append(torch.stack([one, two, other]).cpu().numpy())
    report = {}
    for kind, (count, rows) in found.items():
        one, two, other = np.concatenate(rows, 1)
        ends = np.cumsum([row.shape[1] for row in rows])
        plain, chain, choice = walk(one, two, other, np.r_[0, ends[:-1]], ends)
        report[kind] = dict(positions=int(count), first=round(float(one.mean()), 4), second=round(float(two[one].mean()), 4), other=round(float(other.mean()), 4),
                            lanes2=round(plain, 4), chain3=round(chain, 4), choice3=round(choice, 4))
        arrays[kind] = np.concatenate(rows, 1)
    for name in ('old', 'new', 'own'):
        some = [value for kind, value in report.items() if kind.startswith(name)]
        if some:
            report[name + ' mean'] = {key: round(sum(v[key] for v in some) / len(some), 4) for key in some[0]}
    np.savez(args.out.with_suffix('.walk.npz'), **arrays)
    torch.save(dict(memory=args.memory, seed=args.seed, state={name: value.cpu() for name, value in net.state_dict().items()}), args.out)
    print(json.dumps(dict(memory=args.memory, seed=args.seed, steps=step, report=report)))


if __name__ == '__main__':
    main()

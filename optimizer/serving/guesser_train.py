"""Train the guesser of ADR-0023 on single positions, with any number of the model's states as inputs.

  python -m optimizer.serving.guesser_train --texts A.json... --states A.npy... [--middle A-21.npy...]
      --checkpoint DIR --out MODEL.pt [--seconds 600] [--words 4096] [--everything]

Batches are positions drawn from all texts, not whole texts: more steps in the same time and no
correlated batches. `--window L` draws runs of L neighbouring positions instead, which a memory needs:
`--memory ssm` adds a diagonal state-space memory of the positions before, and the gated part gives up as
many weights as the memory has. Compare it with the same `--window` without a memory. `--middle` adds the state after an inner layer, scaled to unit RMS, as a further
input. One source in ten is held out (draft_train.py); `--everything` trains on those too, for the
final model once the recipe is chosen, and then reports nothing about quality.
"""
import argparse
from collections import Counter
import glob
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from optimizer.serving.draft_train import is_validation

WIDTH = 1024
STATES = 256


class Guesser(nn.Module):
    """x = N(A h + B e + C m); y = x + D(silu(G x + R s) * U x); word scores = T N(y).

    With a memory, s[t] = a s[t-1] + (1-a) S x[t] with one learned a a state; without one R s is absent.
    """

    def __init__(self, table, middle, memory=None):
        super().__init__()
        def linear():
            return nn.Linear(WIDTH, WIDTH, bias=False)
        self.hidden, self.token = linear(), linear()
        self.middle = linear() if middle else None
        self.first, self.last = nn.RMSNorm(WIDTH), nn.RMSNorm(WIDTH)
        inner = WIDTH - (round((2 * WIDTH + 1) * STATES / (3 * WIDTH + STATES)) if memory else 0)      # as many weights as S, R and a
        self.gate, self.up = (nn.Linear(WIDTH, inner, bias=False) for _ in range(2))
        self.down, self.out = nn.Linear(inner, WIDTH, bias=False), linear()
        self.write = self.read = None
        if memory:
            self.write, self.read = nn.Linear(WIDTH, STATES, bias=False), nn.Linear(STATES, inner, bias=False)
            self.pole = nn.Parameter(torch.linspace(-2.0, 5.0, STATES))
        self.drop = nn.Dropout(0.1)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer('table', table, persistent=False)

    def merge(self, h, e, m=None):
        return self.first(self.hidden(h) + self.token(e) + (self.middle(m) if self.middle is not None else 0))

    def remember(self, u, window):
        """The memory after each position of runs of ``window`` positions, each run from an empty memory."""
        a, age = torch.sigmoid(self.pole), torch.arange(window, device=u.device)
        age = age[:, None] - age
        kernel = torch.where(age >= 0, a[:, None, None] ** age.clamp(min=0), 0.0) * (1 - a)[:, None, None]
        runs = u.reshape(-1, window, STATES).permute(2, 1, 0)                       # state, position, run
        return torch.bmm(kernel, runs).permute(2, 1, 0).reshape(-1, STATES)

    def score(self, x, s=None):
        gate = self.gate(x) if s is None else self.gate(x) + self.read(s)
        y = x + self.drop(self.down(nn.functional.silu(gate) * self.up(x)))
        return self.scale * (self.out(self.last(y)) @ self.table.T)

    def forward(self, h, e, m=None, window=1):
        x = self.merge(h, e, m)
        return self.score(x, None if self.write is None else self.remember(self.write(x), window))


class Positions:
    """Position i holds the state that picked token[i]; the guess is for the token after it."""

    def __init__(self, texts, states, middle, embedding):
        rows = [row for name in texts for row in json.load(open(name))]
        self.parts, self.middle = ([np.load(name, mmap_mode='r') for name in names] for names in (states, middle))
        self.starts = np.r_[0, np.cumsum([len(part) for part in self.parts])]
        lengths = [len(row['output']) for row in rows]
        if self.starts[-1] != sum(lengths) or self.middle and [len(p) for p in self.middle] != [len(p) for p in self.parts]:
            raise SystemExit('states and texts do not match')
        self.token = np.concatenate([row['output'] for row in rows])
        self.valid = np.repeat([is_validation(row['source']) for row in rows], lengths)
        self.last = np.zeros(len(self.token), bool)
        self.last[np.cumsum(lengths) - 1] = True
        self.scale = float(np.abs(self.parts[0][:50000].astype(np.float32)).mean())
        self.embedding = embedding

    def rows(self, parts, index):
        out, order = np.empty((len(index), WIDTH), np.float32), np.argsort(index)      # files are read in order
        for part, start in zip(parts, self.starts):
            here = order[(index[order] >= start) & (index[order] < start + len(part))]
            out[here] = part[index[here] - start]
        return torch.from_numpy(out)

    def inputs(self, index, device):
        found = [self.rows(self.parts, index) / self.scale, self.embedding[self.token[index]]]
        if self.middle:
            found.append(self.rows(self.middle, index))
        return [value.to(device) for value in found]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--texts', nargs='+', required=True)
    parser.add_argument('--states', nargs='+', required=True)
    parser.add_argument('--middle', nargs='*', default=[])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=600)
    parser.add_argument('--words', type=int, default=4096)
    parser.add_argument('--batch', type=int, default=2048)
    parser.add_argument('--soft', type=float, default=0, help="share of the loss that asks for the model's own probabilities")
    parser.add_argument('--window', type=int, default=1, help='neighbouring positions drawn together')
    parser.add_argument('--memory', choices=('ssm',))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--everything', action='store_true')
    parser.add_argument('--classes', type=int, help='train on the most frequent tokens only: faster steps')
    parser.add_argument('--start', type=Path, help='go on from the weights of a model trained on the same texts')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    with safe_open(glob.glob(args.checkpoint + '/*.safetensors')[0], 'pt') as file:
        embedding = file.get_tensor('model.embed_tokens.weight').float()
    deviation = float(embedding.std())
    embedding = embedding / deviation
    data = Positions(args.texts, args.states, args.middle, embedding)
    fitting = np.ones(len(data.token), bool) if args.everything else ~data.valid
    ranked = [token for token, _ in Counter(data.token[fitting].tolist()).most_common(args.classes)]
    place = np.full(len(embedding), -1)
    place[ranked] = np.arange(len(ranked))
    label = np.where(data.last, -2, place[np.r_[data.token[1:], 0]])
    train, valid = np.flatnonzero(fitting & (label >= 0)), np.flatnonzero(data.valid & ~data.last)
    print(len(train), 'training positions,', len(valid), 'validation positions,', len(ranked), 'words', flush=True)
    positions = len(train)
    if args.window > 1:                            # whole runs inside one text, every label known
        usable = np.r_[0, np.cumsum(fitting & (label >= 0))]
        train = np.flatnonzero(usable[args.window:] - usable[:-args.window] == args.window)
    torch.manual_seed(args.seed)
    random, net = np.random.default_rng(args.seed), Guesser(embedding[ranked].to(device), bool(args.middle), args.memory).to(device)
    if args.start:
        saved = torch.load(args.start, weights_only=True)
        if saved['words'][:len(ranked)] != ranked[:len(saved['words'])] or abs(saved['scale'] - data.scale) > 1e-6 * data.scale:
            raise SystemExit('the starting model comes from other texts')
        net.load_state_dict(saved['state'])
    print(sum(value.numel() for value in net.parameters()), 'weights', flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    start, step = time.time(), 0
    while (done := (time.time() - start) / args.seconds) < 1:
        for group in optimizer.param_groups:
            group['lr'] = 1e-3 * min(1, (step + 1) / 100) * (1 - 0.97 * done)
        index = random.choice(train, args.batch // args.window, replace=False)
        index = (index[:, None] + np.arange(args.window)).reshape(-1)
        optimizer.zero_grad()
        scores = net(*data.inputs(index, device), window=args.window)
        loss = (1 - args.soft) * nn.functional.cross_entropy(scores, torch.from_numpy(label[index]).to(device))
        if args.soft:                              # the state that picked the next token gives its probabilities
            target = (data.rows(data.parts, index + 1).to(device) * deviation @ net.table.T).softmax(-1)
            loss = loss + args.soft * nn.functional.cross_entropy(scores, target)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        step += 1
    report = dict(steps=step, epochs=round(step * args.batch / positions, 1), window=args.window, memory=args.memory, seed=args.seed)
    if not args.everything:
        net.eval()
        right = np.zeros(len(data.token), bool)
        states = np.zeros((len(data.token), STATES), np.float32) if args.memory else None
        with torch.no_grad():
            if args.memory:                        # the memory runs over each whole text
                every, a = np.flatnonzero(data.valid), torch.sigmoid(net.pole).cpu().numpy()
                for first in range(0, len(every), 4096):
                    index = every[first:first + 4096]
                    states[index] = net.write(net.merge(*data.inputs(index, device))).cpu().numpy()
                state = np.zeros(STATES, np.float32)
                for i in every:
                    states[i] = state = a * state + (1 - a) * states[i]
                    if data.last[i]:
                        state = np.zeros(STATES, np.float32)
            for first in range(0, len(valid), 4096):
                index = valid[first:first + 4096]
                held = None if states is None else torch.from_numpy(states[index]).to(device)
                right[index] = net.score(net.merge(*data.inputs(index, device)), held)[:, :args.words].argmax(1).cpu().numpy() == label[index]
        report.update(right=round(float(right[valid].mean()), 4))
        np.savez(args.out.with_suffix('.right.npz'), positions=valid, right=right[valid])
    torch.save(dict(variant=args.memory or ('wide' if not args.middle else 'middle'), words=ranked, scale=data.scale,
                    state={name: value.cpu() for name, value in net.state_dict().items()}), args.out)
    print(json.dumps(report))


if __name__ == '__main__':
    main()

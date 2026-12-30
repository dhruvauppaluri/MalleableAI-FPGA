"""Train the guesser of ADR-0023 on more states than fit in memory, on one CUDA GPU.

  python -m optimizer.serving.stream_train --data STEM... --checkpoint DIR --out MODEL.pt [--seconds 1800] [--blocks 1] [--start MODEL.pt]

STEM.json, STEM.npy and STEM-21.npy are texts with their states (own_texts.py, states.py). A thread copies runs of positions from
random places of all files into a buffer on the GPU, and every batch is drawn from the whole buffer. The target is the model's own
probabilities for the next token, as in guesser_train.py --soft 1. Held-out sources (draft_train.is_validation) are never trained on;
the report gives the share of right guesses on them by kind of text. ``--blocks`` repeats the gated part, each with its own weights.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from optimizer.serving.draft_train import is_validation
from optimizer.serving.guesser_export import file_with

WIDTH = int(os.environ.get('GUESSER_WIDTH', 1024))          # the model's own: 1,024 for Qwen3-0.6B, 2,048 for Qwen3-1.7B


class Guesser(nn.Module):
    """x = N(A h + B e + C m); x += D(silu(G N'x) * U N'x) for each block; word scores = T N(x). N' is absent in the first block."""

    def __init__(self, blocks=1, inner=WIDTH, drop=0.05):
        super().__init__()
        self.hidden, self.token, self.middle, self.out = (nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(4))
        self.first, self.last = nn.RMSNorm(WIDTH), nn.RMSNorm(WIDTH)
        self.gate, self.up, self.down = nn.Linear(WIDTH, inner, bias=False), nn.Linear(WIDTH, inner, bias=False), nn.Linear(inner, WIDTH, bias=False)
        self.more = nn.ModuleList(nn.ModuleDict(dict(norm=nn.RMSNorm(WIDTH), gate=nn.Linear(WIDTH, inner, bias=False), up=nn.Linear(WIDTH, inner, bias=False),
                                                     down=nn.Linear(inner, WIDTH, bias=False))) for _ in range(blocks - 1))
        self.drop, self.scale = nn.Dropout(drop), nn.Parameter(torch.tensor(1.0))

    def forward(self, h, e, m):
        """The vector whose products with the table's rows are the scores."""
        x = self.first(self.hidden(h) + self.token(e) + self.middle(m))
        x = x + self.drop(self.down(nn.functional.silu(self.gate(x)) * self.up(x)))
        for block in self.more:
            u = block['norm'](x)
            x = x + self.drop(block['down'](nn.functional.silu(block['gate'](u)) * block['up'](u)))
        return self.scale * self.out(self.last(x))


class Texts:
    def __init__(self, stem):
        rows, self.stem = json.load(open(stem + '.json')), stem
        lengths = [len(row['output']) for row in rows]
        self.final, self.middle = np.load(stem + '.npy', mmap_mode='r'), np.load(stem + '-21.npy', mmap_mode='r')
        if not len(self.final) == len(self.middle) == sum(lengths):
            raise SystemExit(stem + ': states and texts do not match')
        self.token = np.concatenate([row['output'] for row in rows])
        own = Path(stem).name.startswith('own')
        held = [is_validation(row['source']) for row in rows]
        self.valid = np.repeat(held, lengths)
        self.kind = np.repeat([('own ' if own else 'new ' if 'broad' in stem else 'old ') + (row['task'] if own or 'broad' in stem else 'kinds') for row in rows], lengths)
        self.last = np.zeros(len(self.token), bool)
        self.last[np.cumsum(lengths) - 1] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', nargs='+', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=1800)
    parser.add_argument('--classes', type=int, default=16384, help='the most frequent tokens, in this order')
    parser.add_argument('--words', type=int, default=8192, help='length of the word list in the report')
    parser.add_argument('--batch', type=int, default=4096)
    parser.add_argument('--rate', type=float, default=1e-3)
    parser.add_argument('--blocks', type=int, default=1)
    parser.add_argument('--inner', type=int, default=WIDTH)
    parser.add_argument('--buffer', type=int, default=900_000, help='positions held on the GPU')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--start', type=Path, help='report on this model, and train on from it unless --seconds is 0')
    args = parser.parse_args()
    texts = [Texts(stem) for stem in args.data]
    with safe_open(file_with(args.checkpoint), 'pt') as file:
        embedding = file.get_tensor('model.embed_tokens.weight').float()
    deviation = float(embedding.std())
    embedding = (embedding / deviation).cuda()
    saved = torch.load(args.start, weights_only=True) if args.start else None
    if saved:
        ranked, scale = saved['words'][:args.classes], saved['scale']
    else:
        count = Counter()
        for part in texts:
            count.update(part.token[~part.valid].tolist())
        ranked, scale = [token for token, _ in count.most_common(args.classes)], float(np.abs(texts[0].final[:50000].astype(np.float32)).mean())
    place = np.full(len(embedding), -1)
    place[ranked] = np.arange(len(ranked))
    for part in texts:
        part.next = np.r_[part.token[1:], 0]
        part.use = ~part.valid & ~part.last & (place[part.next] >= 0)
    torch.manual_seed(args.seed)
    random, net, table = np.random.default_rng(args.seed), Guesser(args.blocks, args.inner).cuda(), embedding[ranked]
    if saved:
        missing = net.load_state_dict(saved['state'], strict=False)
        print('start', args.start.name, 'new', missing.missing_keys, 'left out', missing.unexpected_keys)

    groups = {}
    for part in texts:
        for kind in np.unique(part.kind[part.valid]):
            index = np.flatnonzero(part.valid & ~part.last & (part.kind == kind))
            groups.setdefault(str(kind), []).append((part, np.sort(np.random.default_rng(0).choice(index, min(len(index), 3000), replace=False))))
    held = {}
    for kind, found in groups.items():
        join = lambda take: torch.from_numpy(np.concatenate([take(part, index) for part, index in found]))
        held[kind] = [join(lambda p, i: p.final[i]), join(lambda p, i: p.token[i]), join(lambda p, i: p.middle[i]), join(lambda p, i: place[p.next[i]])]
        if len(held[kind][1]) > 12000:
            pick = torch.randperm(len(held[kind][1]), generator=torch.Generator().manual_seed(0))[:12000]
            held[kind] = [value[pick] for value in held[kind]]

    def report():
        net.eval()
        right = {}
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            for kind, (h, t, m, y) in held.items():
                score = torch.cat([(net(h[i:i + 4096].cuda().float() / scale, embedding[t[i:i + 4096].cuda()], m[i:i + 4096].cuda().float()) @ table[:args.words].T).argmax(1).cpu()
                                   for i in range(0, len(t), 4096)])
                right[kind] = round(float((score == y).float().mean()), 4)
        net.train()
        for name in ('old', 'new', 'own'):
            some = [value for kind, value in right.items() if kind.startswith(name)]
            if some:
                right[name + ' mean'] = round(sum(some) / len(some), 4)
        return right

    train = sum(int(part.use.sum()) for part in texts)
    print(train, 'training positions,', sum(p.numel() for p in net.parameters()), 'weights,', {kind: len(value[1]) for kind, value in held.items()}, flush=True)
    if not args.seconds:
        print(json.dumps(report()))
        return
    size, run = args.buffer, 4096
    keep = [torch.zeros(size, WIDTH, dtype=torch.float16, device='cuda') for _ in range(2)]
    token, usable = torch.zeros(size, dtype=torch.long, device='cuda'), torch.zeros(size, dtype=torch.bool, device='cuda')
    share, slots = np.array([len(part.token) for part in texts], float), size // run
    share /= share.sum()
    loaded, used, halt = [0], [0], threading.Event()

    def fill():
        draw, stream = np.random.default_rng(args.seed + 1), torch.cuda.Stream()
        while not halt.is_set():
            if loaded[0] * run > size + used[0] / 2:   # every position is drawn about twice while it is here
                time.sleep(0.002)
                continue
            part = texts[draw.choice(len(texts), p=share)]
            a = int(draw.integers(0, max(1, len(part.token) - run)))
            b = min(a + run, len(part.token))
            rows = [torch.from_numpy(np.array(x[a:b])).pin_memory() for x in (part.final, part.middle, part.token)]
            good = part.use[a:b].copy()
            good[-1] = False                        # its next state is not here
            at = loaded[0] % slots * run
            with torch.cuda.stream(stream):
                usable[at:at + run] = False
                for target, value in zip((*keep, token), rows):
                    target[at:at + b - a] = value.cuda(non_blocking=True)
                usable[at:at + b - a] = torch.from_numpy(good).cuda()
            stream.synchronize()
            loaded[0] += 1

    threads = [threading.Thread(target=fill, daemon=True)]
    threads[0].start()
    while loaded[0] < slots:
        time.sleep(0.2)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=0.05, fused=True)
    start, step, shown, total = time.time(), 0, 0, 0.0
    while (done := (time.time() - start) / args.seconds) < 1:
        for group in optimizer.param_groups:
            group['lr'] = args.rate * min(1, (step + 1) / 200) * (1 - 0.98 * done)
        index = torch.randint(0, size - 1, (args.batch * 5 // 4,), device='cuda')
        index = index[usable[index]]
        with torch.no_grad():
            target = (keep[0][index + 1].float() * deviation @ table.T).softmax(-1)
            inputs = keep[0][index].float() / scale, embedding[token[index]], keep[1][index].float()
        with torch.autocast('cuda', torch.bfloat16):
            scores = net(*inputs) @ table.T
        loss = nn.functional.cross_entropy(scores.float(), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        step += 1
        used[0] = step * args.batch
        if step % 100 == 0:
            total = float(loss.detach())
        if done * 10 >= shown + 1:
            shown += 1
            right = report()
            print(round(time.time() - start), 's', step, 'steps', round(total, 3), 'loss', loaded[0] * run, 'loaded', {k: v for k, v in right.items() if 'mean' in k}, flush=True)
    halt.set()
    threads[0].join()
    right = report()
    torch.save(dict(variant='middle', words=ranked, scale=scale, blocks=args.blocks, state={name: value.cpu() for name, value in net.state_dict().items()}), args.out)
    print(json.dumps(dict(steps=step, passes=round(step * args.batch / train, 1), loaded=round(loaded[0] * run / train, 1), blocks=args.blocks, inner=args.inner, seed=args.seed, right=right)))


if __name__ == '__main__':
    main()

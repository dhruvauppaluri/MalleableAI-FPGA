"""Train guessers of equal size and write what each proposes, for validation or final text.

  train  --texts A.json B.json --states A.npz B.npz --checkpoint DIR --out DIR [--kinds ...] [--seeds 2] [--seconds 300]
  apply  --texts F.json --states F.npz --checkpoint DIR --out DIR --name final

`train` holds out one source in ten for validation. `apply` runs saved models on other text.
For every text the output holds, for each turn, whether the proposal was right, its
confidence, and the same for copied guesses. Policies are chosen from these files.
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open

from optimizer.serving.draft import KINDS, Guesser
from optimizer.serving.guess import guesses

SHAPES = {'head': (336, 0), 'gru': (256, 128), 'ssm': (272, 256)}
LENGTH = 320


def read(texts, states):
    rows, hidden = [], []
    for t, s in zip(texts, states, strict=True):
        part, z = json.load(open(t)), np.load(s)
        at, h = np.r_[0, np.cumsum(z['length'])], z['hidden']
        rows += part
        hidden += [h[at[i]:at[i + 1]] for i in range(len(part))]
    keep = [i for i, r in enumerate(rows) if len(r['output']) >= 16]
    return [rows[i] for i in keep], [hidden[i] for i in keep]


def is_validation(source):
    return hashlib.sha256(('draft ' + source).encode()).digest()[0] % 10 == 0


class Data:
    def __init__(self, rows, hidden, embedding, short, scale, device):
        self.rows, self.hidden, self.embedding, self.scale, self.device = rows, hidden, embedding, scale, device
        self.where = {t: k for k, t in enumerate(short)}

    def batch(self, ids):
        longest = max(min(LENGTH, len(self.rows[i]['output'])) for i in ids) - 1
        wide = self.embedding.shape[1]
        h, e = torch.zeros(len(ids), longest, wide), torch.zeros(len(ids), longest, wide)
        y = torch.full((len(ids), longest), -100)
        for k, i in enumerate(ids):
            o = self.rows[i]['output'][:LENGTH]
            n = len(o) - 1
            h[k, :n] = torch.from_numpy(self.hidden[i][:n].astype(np.float32)) / self.scale
            e[k, :n] = self.embedding[o[:n]]
            y[k, :n] = torch.tensor([self.where.get(t, -1) for t in o[1:n + 1]])
        return h.to(self.device), e.to(self.device), y.to(self.device)


def propose(net, data, ids):
    """Per text: columns right, confidence, copy right, copy match length."""
    out = []
    net.eval()
    with torch.no_grad():
        for k in range(0, len(ids), 16):
            part = ids[k:k + 16]
            h, e, y = data.batch(part)
            p, a = net(h, e).softmax(-1).max(-1)
            for r, i in enumerate(part):
                n = min(LENGTH, len(data.rows[i]['output'])) - 1
                copy = guesses(data.rows[i]['prompt'], data.rows[i]['output'])[:n]
                out.append(np.stack([(a[r, :n] == y[r, :n]).cpu().numpy(), p[r, :n].cpu().numpy(), copy[:, 0], copy[:, 1]], 1).astype(np.float32))
    return out


def save(path, rows, ids, proposals):
    np.savez(path, values=np.concatenate(proposals), length=np.array([len(p) for p in proposals]),
             prompt=np.array([len(rows[i]['prompt']) for i in ids]),
             task=np.array([rows[i]['task'] for i in ids]), source=np.array([rows[i]['source'] for i in ids]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('train', 'apply'))
    parser.add_argument('--texts', nargs='+', required=True)
    parser.add_argument('--states', nargs='+', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--name', default='final')
    parser.add_argument('--kinds', nargs='+', default=list(KINDS))
    parser.add_argument('--seeds', type=int, default=2)
    parser.add_argument('--seconds', type=float, default=300)
    parser.add_argument('--steps', type=int, default=0, help='train every model for this many steps instead')
    args = parser.parse_args()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    with safe_open(glob.glob(args.checkpoint + '/*.safetensors')[0], 'pt') as f:
        embedding = f.get_tensor('model.embed_tokens.weight').float()
    embedding = embedding / embedding.std()
    rows, hidden = read(args.texts, args.states)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'apply':
        for path in sorted(args.out.glob('*.pt')):
            saved = torch.load(path, weights_only=True)
            net = Guesser(saved['kind'], embedding[saved['short']].to(device), *SHAPES[saved['kind']]).to(device)
            net.load_state_dict(saved['state'])
            ids = list(range(len(rows)))
            save(args.out / f'{args.name}-{path.stem}.npz', rows, ids, propose(net, Data(rows, hidden, embedding, saved['short'], saved['scale'], device), ids))
        return
    valid = [i for i, r in enumerate(rows) if is_validation(r['source'])]
    train = [i for i, r in enumerate(rows) if not is_validation(r['source'])]
    short = sorted({t for i in train for t in rows[i]['output']})
    scale = float(np.mean([np.abs(hidden[i].astype(np.float32)).mean() for i in train[:200]]))
    data, table = Data(rows, hidden, embedding, short, scale, device), embedding[short].to(device)
    print(len(train), 'training texts,', len(valid), 'validation texts, short list', len(short), flush=True)
    for seed in range(args.seeds):
        for kind in args.kinds:
            torch.manual_seed(seed)
            g, net = np.random.default_rng(seed), Guesser(kind, table, *SHAPES[kind]).to(device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)

            def loss(ids):
                h, e, y = data.batch(ids)
                keep = y >= 0
                return torch.nn.functional.cross_entropy(net(h, e)[keep], y[keep])
            best, state, step, start = np.inf, None, 0, time.time()
            while (step < args.steps) if args.steps else (time.time() - start < args.seconds):
                done = step / args.steps if args.steps else (time.time() - start) / args.seconds
                for group in optimizer.param_groups:
                    group['lr'] = 1e-3 * min(1, (step + 1) / 100) * (1 - 0.95 * done)
                net.train()
                optimizer.zero_grad()
                loss(g.choice(train, 12, replace=False)).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                step += 1
                if step % 200 == 0:
                    net.eval()
                    with torch.no_grad():
                        value = float(np.mean([float(loss(valid[k:k + 16])) for k in range(0, len(valid), 16)]))
                    if value < best:
                        best, state = value, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(state)
            proposals = propose(net, data, valid)
            save(args.out / f'validation-{kind}-{seed}.npz', rows, valid, proposals)
            torch.save(dict(kind=kind, state=state, short=short, scale=scale), args.out / f'{kind}-{seed}.pt')
            right = np.concatenate(proposals)
            print(kind, seed, 'steps', step, 'seconds', round(time.time() - start), 'parameters', net.size(), 'validation loss %.3f' % best,
                  'right %.3f' % right[:, 0].mean(), 'copy right %.3f' % right[:, 2].mean(), flush=True)


if __name__ == '__main__':
    main()

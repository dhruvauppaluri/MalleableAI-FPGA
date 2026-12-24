"""How good is a guess that the accelerator can make itself, and how few words does it need?

  python -m optimizer.serving.short_study --texts A.json B.json --states A.npz B.npz --checkpoint DIR --out OUT.json

A weight pass costs a cycle a row for up to 1,024 columns, so a guesser of the model's full width is
as cheap as a narrow one, and what costs time is the number of words it can propose. Variants:
  narrow   the head of draft.py's size (336), hidden state and newest token
  wide     full width, built from the operations the hardware has (RMS norm, gated unit, residual)
  blind    the same without the newest token: could share the pass that picks that token
The words are the most frequent of the training texts. Validation sources only; see draft_train.py.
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

from optimizer.serving.draft_train import Data, is_validation, read

SIZES = (1024, 2048, 4096, 8192, 16384)


class HardwareGuesser(nn.Module):
    """x = N(A h + B e); y = x + D(silu(G x) * U x); word scores = T N(y)."""

    def __init__(self, table, width, token=True):
        super().__init__()
        wide = table.shape[1]
        self.hidden = nn.Linear(wide, width, bias=False)
        self.token = nn.Linear(wide, width, bias=False) if token else None
        self.first, self.last = nn.RMSNorm(width), nn.RMSNorm(width)
        self.gate, self.up = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.down = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(width, wide, bias=False)              # merges with the table afterwards
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer('table', table, persistent=False)

    def forward(self, h, e):
        x = self.first(self.hidden(h) + (self.token(e) if self.token is not None else 0))
        y = x + self.drop(self.down(nn.functional.silu(self.gate(x)) * self.up(x)))
        return self.scale * (self.out(self.last(y)) @ self.table.T)


VARIANTS = {'narrow': dict(width=336), 'wide': dict(width=1024), 'blind': dict(width=1024, token=False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--texts', nargs='+', required=True)
    parser.add_argument('--states', nargs='+', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS))
    parser.add_argument('--seconds', type=float, default=150)
    args = parser.parse_args()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    with safe_open(glob.glob(args.checkpoint + '/*.safetensors')[0], 'pt') as f:
        embedding = f.get_tensor('model.embed_tokens.weight').float()
    embedding = embedding / embedding.std()
    rows, hidden = read(args.texts, args.states)
    valid = [i for i, r in enumerate(rows) if is_validation(r['source'])]
    train = [i for i, r in enumerate(rows) if not is_validation(r['source'])]
    ranked = [t for t, _ in Counter(t for i in train for t in rows[i]['output']).most_common()]
    scale = float(np.mean([np.abs(hidden[i].astype(np.float32)).mean() for i in train[:200]]))
    data = Data(rows, hidden, embedding, ranked, scale, device)
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    print(len(train), 'training texts,', len(valid), 'validation texts,', len(ranked), 'words', flush=True)
    for name in args.variants:
        torch.manual_seed(0)
        g, net = np.random.default_rng(0), HardwareGuesser(embedding[ranked].to(device), **VARIANTS[name]).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)

        def loss(ids):
            h, e, y = data.batch(ids)
            keep = y >= 0
            return nn.functional.cross_entropy(net(h, e)[keep], y[keep])
        best, state, step, start = np.inf, None, 0, time.time()
        while time.time() - start < args.seconds:
            done = (time.time() - start) / args.seconds
            for group in optimizer.param_groups:
                group['lr'] = 1e-3 * min(1, (step + 1) / 100) * (1 - 0.95 * done)
            net.train()
            optimizer.zero_grad()
            loss(g.choice(train, 12, replace=False)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 200 == 0:
                net.eval()
                with torch.no_grad():
                    value = float(np.mean([float(loss(valid[k:k + 16])) for k in range(0, len(valid), 16)]))
                if value < best:
                    best, state = value, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(state)
        net.eval()
        right, total = Counter(), 0
        with torch.no_grad():
            for k in range(0, len(valid), 16):
                h, e, y = data.batch(valid[k:k + 16])
                scores, seen = net(h, e), y != -100                # -1: a word outside the list, always wrong
                total += int(seen.sum())
                for size in (*SIZES, len(ranked)):
                    right[size] += int((scores[..., :size].argmax(-1) == y)[seen].sum())
        results[name] = dict(steps=step, loss=best, right={str(size): n / total for size, n in right.items()})
        torch.save(dict(variant=name, state=state, words=ranked, scale=scale), args.out.with_name(f'{args.out.stem}-{name}.pt'))
        print(name, 'steps', step, 'loss %.3f' % best, {size: round(n / total, 3) for size, n in right.items()}, flush=True)
    args.out.write_text(json.dumps(results, indent=1) + '\n')


if __name__ == '__main__':
    main()

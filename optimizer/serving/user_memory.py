"""A memory of the user for the first guesser: a small state-space model that reads the guesser's own mistakes, over requests.

  python -m optimizer.serving.user_memory train OUT.pt --users STEM... --pool STEM... --checkpoint DIR --first s3.pt --second t3.pt [--kind memory|plain] [--steps 6000]
  python -m optimizer.serving.user_memory score OUT.json --users STEM --checkpoint DIR --first s3.pt --second t3.pt --models NAME=OUT.pt...

After every word the guesser said a vector y (its scores are table @ y) from its last vector z, and the right word becomes known. Each of four heads keeps
M = a M + key(z) x write(right word, y), a matrix that forgets at its own pace a, and adds to the next y what M holds for the new z. A read at a position uses
only words known there. ``--kind plain`` is the control: as many weights, no past. The new part gives zero at the start of training, so both begin as the deployed guesser.
STEM.json, .npy and -21.npy are texts with states; a user is the rows of one `user`. Pool texts have no users: rows of one task make one up.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from compiler.copied_guess import CopiedGuess
from optimizer.serving.adapt import DEVICE, WORDS, Net, Text, compare, load_embedding, load_first, load_second
from optimizer.serving.ahead_train import Second, first_vector
from optimizer.serving.stream_train import WIDTH

HEADS, SIZE, LIVES, RECENT = 4, 64, (60, 500, 4000, 30000), 3000


class Memory(nn.Module):
    def __init__(self, kind='memory', size=SIZE):
        super().__init__()
        inner = HEADS * size
        self.kind, self.size = kind, size
        self.key, self.write, self.gate = nn.Linear(WIDTH, inner), nn.Linear(2 * WIDTH, inner, bias=False), nn.Linear(WIDTH, inner)
        self.add, self.ahead = nn.Linear(inner, WIDTH, bias=False), nn.Linear(inner, WIDTH, bias=False)
        nn.init.zeros_(self.add.weight)
        nn.init.zeros_(self.ahead.weight)
        self.pole = nn.Parameter(torch.tensor([math.log(n) for n in LIVES]))         # log of the words after which 1/e is left
        self.doubt = nn.Parameter(torch.full((HEADS,), 2.0))                         # how much a head must have seen before it speaks up

    def start(self, users):
        device = self.pole.device
        return torch.zeros(users, HEADS, self.size, self.size, device=device), torch.zeros(users, HEADS, device=device)

    def forward(self, z, y, right, valid, state):
        """The notes for each place: `add` of them goes to y, `ahead` of them to the second guesser's vector. z, y, right (embedding of the right next word): users x places x WIDTH; valid: the right word is known."""
        users, places = z.shape[:2]
        if self.kind == 'none':                      # nothing added: guessers of the deployed size
            return z.new_zeros(users, places, HEADS * self.size), state
        value = self.write(torch.cat([right, y], -1)).view(users, places, HEADS, self.size)
        if self.kind == 'plain':                     # the same maps, fed with this place alone: its own z in the place of the past
            value = self.write(torch.cat([z, y], -1)).view(users, places, HEADS, self.size)
            key = torch.tanh(self.key(z)).view(users, places, HEADS, self.size)
            return (value * key).flatten(2) * torch.sigmoid(self.gate(z)), state
        key = nn.functional.normalize(self.key(z).view(users, places, HEADS, self.size), dim=-1)
        rate = -torch.exp(-self.pole)                # log a
        t = torch.arange(places, device=z.device)
        age = (t[:, None] - t[None]).float()
        fade = torch.where(age > 0, torch.exp(age * rate[:, None, None]), 0.0)       # heads x now x then
        weight = fade[None] * valid[:, None, None].float()
        match = torch.einsum('bthk,bihk->bhti', key, key) * weight
        old, seen = state
        since = torch.exp(t[:, None].float() * rate)                                 # now x heads
        read = torch.einsum('bhti,bihv->bthv', match, value) + torch.einsum('bthk,bhkv->bthv', key, old) * since[None, :, :, None]
        count = weight.sum(-1).transpose(1, 2) + seen[:, None] * since[None]
        read = read / (count + nn.functional.softplus(self.doubt))[..., None]
        left = torch.exp((places - t).float()[:, None] * rate)[None] * valid[:, :, None].float()                       # users x then x heads
        after = torch.einsum('bih,bihk,bihv->bhkv', left, key, value) + old * torch.exp(places * rate)[None, :, None, None]
        return read.flatten(2) * torch.sigmoid(self.gate(z)), (after, left.sum(1) + seen * torch.exp(places * rate)[None])


def vectors(net, h, e, m):
    """(z, y): the guesser's last vector and the vector whose products with the table's rows are its scores."""
    z = first_vector(net.module, h.float() / net.scale, e.float(), m.float())
    return z, net.module.scale * net.module.out(z)


def follow(ranked, wanted):
    """The deployed list with the words of `wanted` that it lacks in the places of its rarest words."""
    out, need = list(ranked[:WORDS]), list(dict.fromkeys(wanted))
    have, keep = set(out), set(need)
    new = [w for w in need if w not in have][:WORDS // 2]
    free = [i for i in range(WORDS - 1, -1, -1) if out[i] not in keep][:len(new)]
    for i, w in zip(free, new):
        out[i] = w
    return out


def copy_right(prompt, output):
    """At every place of the answer: is the request's own copied guess of the next word right?"""
    copied, out = CopiedGuess(prompt), []
    for token, after in zip(output, output[1:] + [-1]):
        copied.add(token)
        out.append(copied.find() == after)
    return out


class Users:
    """Texts with their states, in users: self.users is a list of rows of text numbers, in time order."""

    def __init__(self, stems, pool=False, seed=0, part=None):
        self.texts, self.files, self.rows, self.copied = [], [], [], {}
        self.users, by = [], defaultdict(list)
        for stem in stems:
            rows, start = json.load(open(f'{stem}.json')), 0
            self.files.append(tuple(np.load(f'{stem}{end}.npy', mmap_mode='r') for end in ('', '-21')))
            for row in rows:
                n = len(row['output'])
                self.texts.append(Text('dev', row['prompt'], row['output'], (len(self.files) - 1, start)))
                self.rows.append({k: v for k, v in row.items() if k not in ('prompt', 'output')})
                start += n
                if n > 2 and part in (None, row.get('part')):
                    by[row.get('task', 'any') if pool else (len(self.files), row.get('user', row.get('session', row.get('source'))))].append(len(self.texts) - 1)
        if pool:                                     # made-up users: 24 texts of one task, now and then another one's
            draw, every = np.random.default_rng(seed), [i for part in by.values() for i in part]
            for part in by.values():
                part = list(draw.permutation(part))
                self.users += [[int(draw.choice(every)) if draw.random() < 0.15 else int(i) for i in part[a:a + 24]] for a in range(0, len(part), 24)]
        else:
            self.users = [by[key] for key in sorted(by)]

    def states(self, text, a=0, b=None):
        file, start = self.texts[text].span
        n = len(self.texts[text].output)
        rows = slice(start + a, start + (n if b is None else min(b, n)))
        return tuple(np.asarray(x[rows]) for x in self.files[file])


class Stream:
    """The words of one user after the other, `places` at a time."""

    def __init__(self, data, draw, places):
        self.data, self.draw, self.places, self.left = data, draw, places, []

    def next(self):
        parts, need, fresh = [], self.places, not self.left
        while need:
            if not self.left:
                if parts:                            # the user ended: pad, the next call begins with a new one
                    break
                user = self.data.users[self.draw.integers(len(self.data.users))]
                self.left = [(i, 0) for i in user]
            i, a = self.left.pop(0)
            text = self.data.texts[i]
            b = min(a + need, len(text.output))
            h, m = self.data.states(i, a, b + 2)
            out = text.output
            wanted, later = np.zeros((2, b - a, WIDTH), np.float16)
            for ahead, x in ((1, wanted), (2, later)):  # the states after the next words give the model's own chances for them
                got = h[ahead:ahead + b - a]
                x[:len(got)] = got
            if i not in self.data.copied:
                self.data.copied[i] = np.packbits(copy_right(text.prompt, out))
            right = np.unpackbits(self.data.copied[i], count=len(out)).astype(bool)[a:b]
            parts.append((h[:b - a], m[:b - a], np.array(out[a:b]), np.array((out[1:] + [0])[a:b]), np.arange(a, b) < len(out) - 1, right, wanted, later, np.arange(a, b) < len(out) - 2))
            need -= b - a
            if b < len(out):
                self.left.insert(0, (i, b))
        joined = [np.concatenate(x) for x in zip(*parts)]
        short = self.places - len(joined[0])
        return fresh, [np.concatenate([x, np.zeros((short, *x.shape[1:]), x.dtype)]) if short else x for x in joined]


def train(args):
    torch.manual_seed(args.seed)
    draw = np.random.default_rng(args.seed)
    embedding, deviation = load_embedding(args.checkpoint)
    net, ranked = load_first(args.first)
    second = load_second(args.second).train().requires_grad_(True)
    embedding = embedding.to(DEVICE, torch.float16 if DEVICE != 'cpu' else torch.float32)
    net.module.train().requires_grad_(True)
    memory = Memory(args.kind, args.size).to(DEVICE)
    main, pool = Users(args.users), Users(args.pool, pool=True, seed=args.seed) if args.pool else None
    lanes = [Stream(main if pool is None or k < round(args.streams * args.share) else pool, np.random.default_rng([args.seed, k]), args.places) for k in range(args.streams)]
    state = memory.start(args.streams)
    slow = [p for n, p in memory.named_parameters() if n in ('pole', 'doubt')]
    fast = [p for n, p in memory.named_parameters() if n not in ('pole', 'doubt')]
    groups = [dict(params=fast, lr=args.rate, weight_decay=0.01), dict(params=slow, lr=args.rate * 3, weight_decay=0.0),
              dict(params=[*net.module.parameters(), *second.parameters()], lr=args.base_rate, weight_decay=0.05)]
    rates, optimizer, began, shown = [g['lr'] for g in groups], torch.optim.AdamW(groups), time.time(), []
    print(args.kind, sum(p.numel() for p in memory.parameters()) if args.kind != 'none' else 0, 'new weights,', len(main.users), 'users,', len(pool.users) if pool else 0, 'made up from the pool', flush=True)
    base = torch.tensor(ranked[:WORDS], device=DEVICE)
    from concurrent.futures import ThreadPoolExecutor
    workers = ThreadPoolExecutor(8)
    ahead = [workers.submit(lane.next) for lane in lanes]
    for step in range(args.steps):
        rows = [f.result() for f in ahead]
        ahead = [workers.submit(lane.next) for lane in lanes]
        fresh = torch.tensor([row[0] for row in rows], device=DEVICE)
        h, m, tok, nxt, valid, copied, wanted, later, valid2 = (torch.from_numpy(np.stack([row[1][k] for row in rows])).to(DEVICE) for k in range(9))
        state = tuple(torch.where(fresh.view(-1, *[1] * (x.dim() - 1)), torch.zeros_like(x), x) for x in state)
        for group, rate in zip(optimizer.param_groups, rates):
            group['lr'] = rate * min(1, (step + 1) / 100) * (0.02 + 0.98 * (1 + math.cos(math.pi * step / args.steps)) / 2)
        z, y = vectors(net, h, embedding[tok], m)
        notes, state = memory(z, y.detach(), embedding[nxt].float(), valid, state)
        state = tuple(x.detach() for x in state)
        weight = valid.float() * torch.where(copied, args.easy, 1.0)                 # copying has these places already
        pick = torch.multinomial(weight.flatten(), min(args.picks, int((weight > 0).sum())))
        table = embedding[torch.cat([base, torch.unique(nxt[valid])]).unique()].float()
        def miss(vector, target, pick):
            with torch.no_grad():
                want = ((target.flatten(0, 1)[pick].float() * deviation) @ table.T).softmax(-1)
            return -(want * (vector @ table.T).log_softmax(-1)).sum(-1).mean()
        loss = miss((y + memory.add(notes)).flatten(0, 1)[pick], wanted, pick)
        pick2 = pick[valid2.flatten()[pick]]
        after = second(h.flatten(0, 1)[pick2].float() / net.scale, m.flatten(0, 1)[pick2].float(), embedding[nxt.flatten()[pick2]].float(), z.flatten(0, 1)[pick2])
        loss2 = miss(after + memory.ahead(notes.flatten(0, 1)[pick2]), later, pick2)
        optimizer.zero_grad(set_to_none=True)
        (loss + args.later * loss2).backward()
        nn.utils.clip_grad_norm_([*memory.parameters(), *net.module.parameters(), *second.parameters()], 1.0)
        optimizer.step()
        shown.append(torch.stack([loss.detach(), loss2.detach()]))
        if (step + 1) % 200 == 0 or step + 1 == args.steps:
            print(step + 1, 'steps', round(time.time() - began), 's loss %.4f, second %.4f' % tuple(torch.stack(shown[-200:]).mean(0).tolist()),
                  'lives', [round(x) for x in memory.pole.exp().tolist()], 'doubt', [round(x, 1) for x in nn.functional.softplus(memory.doubt).tolist()], flush=True)
    half = lambda module: {k: v.cpu() for k, v in module.state_dict().items()}
    torch.save(dict(kind=args.kind, size=args.size, memory=half(memory), second=half(second), state=half(net.module), scale=net.scale, words=ranked, blocks=1,
                    args={k: str(v) for k, v in vars(args).items()}), args.out)


def load(path):
    saved = torch.load(path, weights_only=True)
    memory = Memory(saved['kind'], saved['size']).to(DEVICE).eval().requires_grad_(False)
    memory.load_state_dict(saved['memory'])
    second = Second(None).to(DEVICE).eval().requires_grad_(False)
    second.load_state_dict(saved['second'])
    return load_first(path)[0], second, memory


@torch.no_grad()
def user_vectors(net, memory, data, user, embedding, how='kept', before=None, places=1024):
    """(z, y, what the notes add to the second guesser's vector) at every place of the user's answers, in order, on DEVICE. `how`: kept over requests, or emptied at each. `before`: another user, read first."""
    zs, ys, ahead, state = [], [], [], memory.start(1) if memory is not None else None
    for number, i in enumerate([*(before or []), *user]):
        text = data.texts[i]
        h, m = (torch.tensor(x).to(DEVICE) for x in data.states(i))
        out = torch.tensor(text.output, device=DEVICE)
        if how == 'emptied' and memory is not None:
            state = memory.start(1)
        for a in range(0, len(out), places):
            b = min(a + places, len(out))
            z, y = vectors(net, h[a:b], embedding[out[a:b]], m[a:b])
            later = torch.zeros_like(y)
            if memory is not None:
                known = torch.arange(a, b, device=DEVICE) < len(out) - 1
                after = embedding[out[torch.arange(a + 1, b + 1, device=DEVICE).clamp(max=len(out) - 1)]].float()
                notes, state = memory(z[None], y[None], after[None], known[None], state)
                y, later = y + memory.add(notes[0]), memory.ahead(notes[0])
            if number >= len(before or []):
                zs.append(z)
                ys.append(y)
                ahead.append(later)
    return torch.cat(zs), torch.cat(ys), torch.cat(ahead)


@torch.no_grad()
def user_looks(z, y, later, second, scale, data, user, embedding, ranked, listing=True):
    """For each request of a user: (words, looks), with a list that follows the request and the user's recent words."""
    found, at, recent = [], 0, []
    for i in user:
        text = data.texts[i]
        n = len(text.output)
        words = follow(ranked, text.prompt + recent) if listing else ranked[:WORDS]
        table = embedding[torch.tensor(words, device=DEVICE)].float()
        top = (y[at:at + n] @ table.T).topk(2, dim=-1)
        h, m = (torch.tensor(x).to(DEVICE).float() for x in data.states(i))
        ahead = (second(h / scale, m, table[top.indices[:, 0]], z[at:at + n]) + later[at:at + n]) @ table.T
        found.append((words, (top.indices[:, 0].cpu().numpy(), top.indices[:, 1].cpu().numpy(), (top.values[:, 0] - top.values[:, 1]).cpu().double().numpy(), ahead.argmax(-1).cpu().numpy())))
        recent = list(dict.fromkeys(text.output[::-1] + text.prompt[::-1] + recent))[:RECENT]
        at += n
    return found


def score(args):
    """Every model on every user, by the card's rules (adapt.walk), today's copies in all arms."""
    from optimizer.serving import adapt
    embedding, _ = load_embedding(args.checkpoint)
    embedding = embedding.to(DEVICE, torch.float16 if DEVICE != 'cpu' else torch.float32)
    (first, ranked), second, data = load_first(args.first), load_second(args.second), Users([args.users], part=args.part)
    models = {name: load(path) for name, path in (x.split('=', 1) for x in args.models)}
    users = data.users[:args.limit]
    arms = {'today': (first, second, None, 'kept', False), 'list': (first, second, None, 'kept', True)}
    if args.same_list:                               # other work than the user's: the deployed list in every arm
        del arms['list']
    for name, (net, ahead, memory) in models.items():
        arms[name] = net, ahead, memory, 'kept', not args.same_list
        if memory.kind == 'memory' and not args.same_list:
            arms[name + ', emptied'], arms[name + ', another past'] = (net, ahead, memory, 'emptied', True), (net, ahead, memory, 'other', True)
    results = {name: [] for name in arms}
    for number, user in enumerate(users):
        for name, (net, ahead, memory, how, listing) in arms.items():
            other = users[(number + len(users) // 3 + 1) % len(users)] if how == 'other' else None
            if other:                                # each request reads the other user's past up to the same request, then nothing of its own user
                parts = [user_vectors(net, memory, data, [i], embedding, before=other[:k]) for k, i in enumerate(user)]
                z, y, later = (torch.cat(x) for x in zip(*parts))
            else:
                z, y, later = user_vectors(net, memory, data, user, embedding, how)
            for i, (words, looks) in zip(user, user_looks(z, y, later, ahead, net.scale, data, user, embedding, ranked, listing)):
                text, r = data.texts[i], None
                r = adapt.walk([text], looks, words, None)[0]
                nxt, index = np.array(text.output[1:]), np.asarray(words)
                hit, own = index[looks[0][:-1]] == nxt, np.array(copy_right(text.prompt, text.output)[:-1], dtype=bool)
                results[name].append(dict(user=number, place=data.rows[i].get('place', 0), main=data.rows[i].get('main', data.rows[i].get('source')), kind=data.rows[i].get('kind'),
                                          tokens=r['tokens'], steps=r['steps'], right=int(hit.sum()), right_no_copy=int(hit[~own].sum()), no_copy=int((~own).sum()), places=len(nxt)))
        print('user', number + 1, 'of', len(users), flush=True)
    json.dump(results, open(args.out, 'w'))
    table(results, args.against)


def over(results, name, ref, keep=lambda r: True):
    """Tokens a step of one arm over another, on the requests that `keep` holds, with a 95% interval over users."""
    pair = []
    for arm in (name, ref):
        total = defaultdict(lambda: [0, 0])
        for r in results[arm]:
            if keep(r):
                total[r['user']][0] += r['tokens']
                total[r['user']][1] += r['steps']
        pair.append(dict(tokens=[total[u][0] for u in sorted(total)], steps=[total[u][1] for u in sorted(total)]))
    found = compare(*pair)
    ratio = [(a / b) / (c / d) for a, b, c, d in zip(pair[0]['tokens'], pair[0]['steps'], pair[1]['tokens'], pair[1]['steps'])]
    return dict(found, users=ratio)


def table(results, against='today'):
    say = lambda c: f'{100*(c["ratio"]-1):+.1f}% [{100*(c["low"]-1):+.1f}, {100*(c["high"]-1):+.1f}]'
    for name, rows in results.items():
        total = {k: sum(r[k] for r in rows) for k in ('tokens', 'steps', 'right', 'places', 'right_no_copy', 'no_copy')}
        line = f'{name:24s} {total["tokens"]/total["steps"]:.3f} first {total["right"]/total["places"]:.3f}, where no copy is right {total["right_no_copy"]/total["no_copy"]:.3f}'
        if name != against:
            c = over(results, name, against)
            line += f' | {say(c)} worst user {100*(min(c["users"])-1):+.1f}% | by requests 1-5, 6-10, 11-15, 16-20, 21-24 {[round(100*(over(results, name, against, lambda r: a <= r["place"] < b)["ratio"]-1), 1) for a, b in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 24)) if any(a <= r["place"] < b for r in rows)]}'
            kinds = sorted({r['main'] for r in rows if r['main']})
            line += f' | {({k: round(100*(over(results, name, against, lambda r: r["main"] == k)["ratio"]-1), 1) for k in kinds})}'
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    fit, test = sub.add_parser('train'), sub.add_parser('score')
    for p in (fit, test):
        p.add_argument('out', type=Path)
        p.add_argument('--checkpoint', required=True)
        p.add_argument('--first', type=Path, required=True)
        p.add_argument('--second', type=Path, required=True)
    fit.add_argument('--users', nargs='+', required=True)
    fit.add_argument('--pool', nargs='*', default=[])
    fit.add_argument('--share', type=float, default=0.75, help='of the streams that are users, not pool')
    fit.add_argument('--kind', choices=('memory', 'plain', 'none'), default='memory')
    fit.add_argument('--size', type=int, default=SIZE, help='of the keys and values of a head')
    fit.add_argument('--later', type=float, default=0.5, help='weight of the second guesser in the loss')
    fit.add_argument('--steps', type=int, default=6000)
    fit.add_argument('--streams', type=int, default=16)
    fit.add_argument('--places', type=int, default=512)
    fit.add_argument('--picks', type=int, default=4096)
    fit.add_argument('--easy', type=float, default=0.25, help='weight of places where the copied guess is right')
    fit.add_argument('--rate', type=float, default=1e-3)
    fit.add_argument('--base-rate', type=float, default=1e-4)
    fit.add_argument('--seed', type=int, default=1)
    test.add_argument('--users', required=True)
    test.add_argument('--models', nargs='+', default=[])
    test.add_argument('--limit', type=int)
    test.add_argument('--part', help='only the rows of this part: dev of the eight workloads')
    test.add_argument('--same-list', action='store_true')
    test.add_argument('--against', default='today')
    args = parser.parse_args()
    {'train': train, 'score': score}[args.command](args)


if __name__ == '__main__':
    main()

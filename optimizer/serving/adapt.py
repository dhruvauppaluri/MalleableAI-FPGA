"""Guessers that adapt to one workload: the arms of docs/v2/workload-guessers/MANIFEST.md.

  python -m optimizer.serving.adapt study DATA_DIR OUT.json --checkpoint DIR --first s3.pt --second t3.pt
      [--only W...] [--arms A,B,C,D,E,F,G] [--seeds 1 2 3] [--part dev|test] [--steps N...] [--ranks R...]
      [--rates R...] [--whole-rates R...] [--second-arm] [--batch N]
  python -m optimizer.serving.adapt report OUT.json [--part dev|test] [--need 4]
  python -m optimizer.serving.adapt online | sessions ...   (optimizer/serving/adapt_online.py)

DATA_DIR/<workload>.json, .npy (final state h, float16) and -21.npy (state after layer 21) come from the text
generator. Rows of the json: task, source, subject, part ('train'|'dev'|'test'), request, prompt, output.
Position i of a text holds the state that picked output[i]. The first guesser at i reads h[i]/scale,
embedding[output[i]] and m[i], and guesses output[i+1]. The second guesses output[i+2] and reads the embedding
of the first guesser's own guess when it is evaluated (as the chip does), and of output[i+1] when it is trained.

Choices (rank, rate, steps, copy memory, lead threshold multiplier) are made on 'dev' by tokens a step; test is
only computed with --part test, and a combination that already has a test record is refused. Results are appended to
OUT.json after each arm, written atomically.
"""
import argparse
from collections import Counter, namedtuple
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from compiler.copied_guess import CopiedGuess, outcome, plan
from optimizer.serving.ahead_train import Second, first_vector
from optimizer.serving.guesser_export import file_with
from optimizer.serving.stream_train import WIDTH, Guesser

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
LEAD = math.log(2)                 # natural-log lead for looking ahead, times the multiplier
MULTIPLIERS = (0.5, 1.0, 2.0)
MEMORY_LONGEST = 8                 # suffix length of a copy memory shared between requests
PARTS = ('train', 'dev', 'test')
WORDS = 8192

Net = namedtuple('Net', 'module scale')                      # module: Guesser; scale: divisor of h (the saved input scale)
Text = namedtuple('Text', 'part prompt output span unseen', defaults=(False,))    # span: its rows of the state arrays; unseen: its pattern is in test only
Pairs = namedtuple('Pairs', 'rows target tok nxt')           # state rows, target rows, token at the position and the next
Data = namedtuple('Data', 'h m e target')                    # device tensors for training
Candidate = namedtuple('Candidate', 'first words delta setting second', defaults=(None,))


class Workload:
    """One workload: its texts (part, prompt, output, span) and the memory-mapped states of their positions."""

    def __init__(self, stem):
        self.name = Path(stem).name
        with open(f'{stem}.json') as file:
            rows = json.load(file)
        self.final = np.load(f'{stem}.npy', mmap_mode='r')
        self.middle = np.load(f'{stem}-21.npy', mmap_mode='r')
        total = sum(len(row['output']) for row in rows)
        if len(self.final) != total or len(self.middle) != total:
            raise SystemExit(f'{stem}: states and texts do not match')
        self.texts, start = [], 0
        for row in rows:
            if row.get('part') not in PARTS:
                raise SystemExit(f'{stem}: a text has no part train, dev or test')
            n = len(row['output'])
            self.texts.append(Text(row['part'], [int(t) for t in row['prompt']], [int(t) for t in row['output']], slice(start, start + n), bool(row.get('unseen'))))
            start += n

    def part(self, name):
        return [text for text in self.texts if text.part == name]

    def counts(self, texts):
        count = Counter()
        for text in texts:
            count.update(text.output)
        return count


def word_list(counts, ranked, size=WORDS):
    """The most frequent tokens of `counts` first, then the deployed ranking `ranked` to fill up; no duplicates."""
    out, seen = [], set()
    for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if len(out) == size:
            break
        if token not in seen:
            out.append(int(token))
            seen.add(int(token))
    for token in ranked:
        if len(out) == size:
            break
        if token not in seen:
            out.append(int(token))
            seen.add(int(token))
    if len(out) != size:
        raise ValueError(f'only {len(out)} distinct words for a list of {size}')
    return out


def load_embedding(checkpoint):
    """The embedding table divided by its standard deviation (as in stream_train.py), and that deviation."""
    from safetensors import safe_open
    with safe_open(file_with(checkpoint), 'pt') as file:
        raw = file.get_tensor('model.embed_tokens.weight').float()
    deviation = float(raw.std())
    return raw / deviation, deviation


def load_first(path):
    saved = torch.load(path, weights_only=True)
    module = Guesser(saved.get('blocks', 1)).to(DEVICE).eval().requires_grad_(False)
    module.load_state_dict(saved['state'])
    return Net(module, float(saved['scale'])), [int(w) for w in saved['words']]


def load_second(path):
    saved = torch.load(path, weights_only=True)
    if saved.get('memory'):
        raise SystemExit('the study takes a second guesser without a memory unit')
    module = Second(None).to(DEVICE).eval().requires_grad_(False)
    module.load_state_dict(saved['state'])
    return module


def to_device(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x, dtype=np.float32 if dtype == torch.float32 else np.float16)).to(DEVICE)


def table_of(embedding, words):
    """Normalised embedding rows of the word list: the rows of the word scores."""
    return embedding[torch.as_tensor(np.asarray(words, dtype=np.int64))].float().to(DEVICE)


def pairs(texts, ahead):
    """Positions with a position `ahead` later in the same text (rows of states, target rows, tokens)."""
    rows, target, tok, nxt = [], [], [], []
    for text in texts:
        n, start = len(text.output), text.span.start
        if n <= ahead:
            continue
        i = np.arange(n - ahead)
        out = np.asarray(text.output, dtype=np.int64)
        rows.append(start + i)
        target.append(start + i + ahead)
        tok.append(out[:n - ahead])
        nxt.append(out[1:n - ahead + 1])
    join = lambda parts: np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    return Pairs(join(rows), join(target), join(tok), join(nxt))


def make_data(workload, pr, embedding, use_next=False):
    """Training tensors of the pairs: the state, the memory, the embedding of the token (or the next one), the target state."""
    tokens = pr.nxt if use_next else pr.tok
    return Data(to_device(workload.final[pr.rows], torch.float16), to_device(workload.middle[pr.rows], torch.float16),
                embedding[torch.as_tensor(tokens, dtype=torch.long)].half().to(DEVICE), to_device(workload.final[pr.target], torch.float16))


def gather(workload, texts):
    """States and tokens of all positions of `texts`, in order: (final, middle, tokens)."""
    rows = np.concatenate([np.arange(t.span.start, t.span.stop) for t in texts]) if texts else np.zeros(0, dtype=np.int64)
    tokens = np.concatenate([np.asarray(t.output, dtype=np.int64) for t in texts]) if texts else np.zeros(0, dtype=np.int64)
    return np.asarray(workload.final[rows]), np.asarray(workload.middle[rows]), tokens


def set_rate(optimizer, rate, step, steps, decay):
    progress = step / max(1, steps)
    factor = 0.5 * (1 + math.cos(math.pi * progress)) if decay == 'cosine' else 1 - progress
    for group in optimizer.param_groups:
        group['lr'] = rate * min(1.0, (step + 1) / 20) * factor


def last_vectors(first, data, batch=2048):
    """The first guesser's last normalised vector at each training position (what the second guesser reads)."""
    out = []
    with torch.no_grad():
        for a in range(0, len(data.h), batch):
            h = data.h[a:a + batch].float() / first.scale
            out.append(first_vector(first.module, h, data.e[a:a + batch].float(), data.m[a:a + batch].float()))
    return torch.cat(out)


def word_scores(first, z, table, delta=None):
    """Scaled scores of the words: scale * (out + B A) z @ table.T, with delta = (B, A) or None."""
    out = z @ first.module.out.weight.T
    if delta is not None:
        B, A = delta
        out = out + (z @ A.T) @ B.T
    return float(first.module.scale) * (out @ table.T)


def fit_low_rank(first, z, target, table, deviation, rank, rate, steps, seed, decay='cosine', batch=1024, weight_decay=0.01):
    """Train B and A of out + B A (B zero at the start) on the last vectors z; everything else is frozen.

    The target is the model's own distribution over the word list: softmax((target * deviation) @ table.T).
    """
    gen = torch.Generator().manual_seed(seed)
    A = nn.Parameter((torch.randn(rank, WIDTH, generator=gen) / math.sqrt(WIDTH)).to(DEVICE))
    B = nn.Parameter(torch.zeros(WIDTH, rank, device=DEVICE))
    optimizer = torch.optim.AdamW([A, B], lr=rate, weight_decay=weight_decay)
    start, losses = time.time(), []
    for step in range(steps):
        set_rate(optimizer, rate, step, steps, decay)
        index = torch.randint(len(z), (min(batch, len(z)),), generator=gen).to(DEVICE)
        with torch.no_grad():
            want = ((target[index].float() * deviation) @ table.T).softmax(-1)
        scores = word_scores(first, z[index], table, (B, A))
        loss = -(want * scores.log_softmax(-1)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            losses.append(round(float(loss.detach()), 5))
    return dict(B=B.detach(), A=A.detach(), seconds=time.time() - start, losses=losses)


def train_copy(module, data, table, deviation, rate, steps, seed, forward, batch=1024, weight_decay=0.05, decay='cosine'):
    """Train a copy of `module`: forward(index) gives the scores of the words for the rows `index` of data."""
    gen = torch.Generator().manual_seed(seed)
    net = copy.deepcopy(module).to(DEVICE).train().requires_grad_(True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=weight_decay)
    start, losses = time.time(), []
    for step in range(steps):
        set_rate(optimizer, rate, step, steps, decay)
        index = torch.randint(len(data.h), (min(batch, len(data.h)),), generator=gen).to(DEVICE)
        with torch.no_grad():
            want = ((data.target[index].float() * deviation) @ table.T).softmax(-1)
        scores = forward(net, index) @ table.T
        loss = -(want * scores.log_softmax(-1)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == steps - 1:
            losses.append(round(float(loss.detach()), 5))
    net.eval().requires_grad_(False)
    return net, time.time() - start, losses


def fit_whole(first, data, table, deviation, rate, steps, seed, batch=1024):
    """Train a copy of the whole first guesser from `first`, with the same loss. Returns (Net, seconds, losses)."""
    def forward(net, index):
        return net(data.h[index].float() / first.scale, data.e[index].float(), data.m[index].float())
    net, seconds, losses = train_copy(first.module, data, table, deviation, rate, steps, seed, forward, batch)
    return Net(net, first.scale), seconds, losses


def fit_second(second, scale, z, data, table, deviation, rate, steps, seed, batch=1024):
    """Train a copy of the second guesser for the first guesser whose last vectors are z (rows aligned with data)."""
    def forward(net, index):
        return net(data.h[index].float() / scale, data.m[index].float(), data.e[index].float(), z[index])
    return train_copy(second, data, table, deviation, rate, steps, seed, forward, batch)


def looks(first, second, inputs, embedding, words, delta=None, batch=2048):
    """For every position: the first guesser's best word and runner-up (indices into words), its lead in natural-log
    units, and the second guesser's best word given the best (indices into words)."""
    h_all, m_all, tokens = inputs
    table = table_of(embedding, words)
    delta = None if delta is None else tuple(torch.as_tensor(x).float().to(DEVICE) for x in delta)
    found = [[], [], [], []]
    with torch.no_grad():
        for a in range(0, len(tokens), batch):
            b = min(a + batch, len(tokens))
            h = to_device(h_all[a:b]) / first.scale
            m = to_device(m_all[a:b])
            e = embedding[torch.as_tensor(tokens[a:b], dtype=torch.long)].float().to(DEVICE)
            z = first_vector(first.module, h, e, m)
            top = word_scores(first, z, table, delta).topk(2, dim=-1)
            best = top.indices[:, 0]
            ahead = second(h, m, table[best], z) @ table.T
            for slot, value in zip(found, (best, top.indices[:, 1], top.values[:, 0] - top.values[:, 1], ahead.argmax(-1))):
                slot.append(value.cpu())
    return tuple(torch.cat(slot).numpy() for slot in found[:2]) + (torch.cat(found[2]).double().numpy(), torch.cat(found[3]).numpy())


def remember(memory, texts):
    """Add whole requests to a copy memory shared between requests, without scoring them."""
    for text in texts:
        copied = CopiedGuess(text.prompt, memory=memory, longest=MEMORY_LONGEST)
        for token in text.output:
            copied.add(token)


def walk(texts, looks, words, memory, threshold=LEAD, copies=True):
    """Steps of the card over whole outputs, by the rules of compiler/copied_guess.py and guesser_export.three_lanes.

    `looks` are four arrays over all positions of `texts` in order (best, runner-up, lead, second guess; the best and
    the others are indices into `words`). A step at output position k decides from the looks at k and from the text up
    to k only; the outcome uses the tokens after it and is counted, as the card does. A step keeping more than is left
    counts only the tokens left. `memory` None gives each request a fresh copy memory; a dict is shared across requests
    and each request is added after it is scored. Returns one dict per request.
    """
    best, other, lead, ahead = (np.asarray(x) for x in looks)
    results, offset = [], 0
    for text in texts:
        out, n = text.output, len(text.output)
        copied = None
        if copies:
            copied = CopiedGuess(text.prompt) if memory is None else CopiedGuess(text.prompt, memory=memory, longest=MEMORY_LONGEST)
        added = tokens = steps = chains = forks = 0
        kept_counts, trace, k = [0, 0, 0], [], 0
        while k < n - 1:
            if copied is not None:
                while added <= k:
                    copied.add(out[added])
                    added += 1
            i = offset + k
            kind, *sources, second, third = plan(copied, words, threshold, int(best[i]), int(other[i]), float(lead[i]), int(ahead[i]))
            nxt = out[k + 1]
            after = out[k + 2] if k + 2 < n else None
            kept, _ = outcome(kind, (nxt, after), second, third)
            if copied is not None:
                copy = copied.find()
                if copy is not None:
                    copied.score(words[int(best[i])] == nxt, copy == nxt)
            tokens += min(kept, n - 1 - k)
            steps += 1
            chains += kind == 'chain'
            forks += kind == 'fork'
            kept_counts[kept - 1] += 1
            trace.append((k, kept, kind, *sources))
            k += kept
        if memory is not None and copied is not None:
            for token in out[added:]:
                copied.add(token)
        results.append(dict(tokens=tokens, steps=steps, chains=chains, forks=forks, kept=kept_counts, trace=trace))
        offset += n
    return results


def compare(a, b, seed=0, draws=10000):
    """Tokens a step of a over b, with a 95% interval from a paired bootstrap over requests (10,000 draws).

    a and b are dicts with 'tokens' and 'steps' arrays, one entry a request, in the same order.
    """
    ta, sa = np.asarray(a['tokens'], float), np.asarray(a['steps'], float)
    tb, sb = np.asarray(b['tokens'], float), np.asarray(b['steps'], float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(ta), size=(draws, len(ta)))
    ratio = (ta[index].sum(1) / sa[index].sum(1)) / (tb[index].sum(1) / sb[index].sum(1))
    low, high = np.percentile(ratio, [2.5, 97.5])
    return dict(ratio=float((ta.sum() / sa.sum()) / (tb.sum() / sb.sum())), low=float(low), high=float(high))


def request_rows(results):
    return [{key: r[key] for key in ('tokens', 'steps', 'chains', 'forks', 'kept')} for r in results]


def mix_data(loaded, count, seed, embedding):
    """`count` training positions drawn evenly from the train texts of all workloads (the rest from the others if short)."""
    rng = np.random.default_rng(seed)
    pools = {name: pairs(w.part('train'), 1) for name, w in loaded.items()}
    names = sorted(pools)
    quota = [count // len(names) + (1 if k < count % len(names) else 0) for k in range(len(names))]
    picked = {name: [] for name in names}
    left = {name: np.arange(len(pools[name].rows)) for name in names}
    for name, q in zip(names, quota):
        take = min(q, len(left[name]))
        chosen = rng.choice(left[name], take, replace=False) if take else np.zeros(0, dtype=np.int64)
        picked[name].append(chosen)
        left[name] = np.setdiff1d(left[name], chosen)
    deficit = count - sum(len(a) for arrays in picked.values() for a in arrays)
    if deficit > 0:
        rest = [(name, i) for name in names for i in left[name]]
        for j in rng.choice(len(rest), min(deficit, len(rest)), replace=False):
            name, i = rest[j]
            picked[name].append(np.array([i]))
    parts = []
    for name in names:
        if picked[name]:
            index = np.concatenate(picked[name])
            pr = pools[name]
            sub = Pairs(pr.rows[index], pr.target[index], pr.tok[index], pr.nxt[index])
            parts.append(make_data(loaded[name], sub, embedding))
    return Data(*(torch.cat([getattr(p, field) for p in parts]) for field in Data._fields))


def second_of(cand, ctx):
    return ctx.second if cand.second is None else cand.second


def prediction_metrics(texts, found, words, results):
    """Over all positions with a known next token: share of next tokens outside the list, first guess right, runner-up
    right, second guess right given the first right, and the chains and forks of the walk."""
    best, other, _, ahead = (np.asarray(x) for x in found)
    word_at, in_list = np.asarray(words), set(words)
    count = dict(positions=0, outside=0, first=0, runner_up=0, second_base=0, second_right=0)
    offset = 0
    for text in texts:
        out, n = np.asarray(text.output), len(text.output)
        for k in range(n - 1):
            i, nxt = offset + k, out[k + 1]
            count['positions'] += 1
            count['outside'] += int(nxt) not in in_list
            first_ok = bool(word_at[best[i]] == nxt)
            count['first'] += first_ok
            count['runner_up'] += bool(word_at[other[i]] == nxt)
            if first_ok and k + 2 < n:
                count['second_base'] += 1
                count['second_right'] += bool(word_at[ahead[i]] == out[k + 2])
        offset += n
    p = max(count['positions'], 1)
    b = max(count['second_base'], 1)
    return dict(positions=count['positions'], outside=count['outside'] / p, first=count['first'] / p,
                runner_up=count['runner_up'] / p, second_given_first=count['second_right'] / b,
                second_base=count['second_base'], chains=sum(r['chains'] for r in results), forks=sum(r['forks'] for r in results))


def record(W, arm, seed, part, setting, texts, found, words, results):
    return dict(workload=W.name, arm=arm, seed=seed, part=part, setting=setting,
                requests=[dict(r, unseen=text.unseen) for r, text in zip(request_rows(results), texts)], metrics=prediction_metrics(texts, found, words, results))


def candidates_for(arm, W, seed, ctx):
    """The candidates of an arm for workload W: (Candidates, memory options, multipliers)."""
    args, emb, train = ctx.args, ctx.embedding, W.part('train')
    c_words = word_list(W.counts(train), ctx.ranked)
    if arm == 'A':
        return [Candidate(ctx.first, ctx.ranked[:WORDS], None, dict(arm='A'))], [False], [1.0]
    if arm == 'B':
        return [Candidate(ctx.first, ctx.ranked[:WORDS], None, dict(arm='B'))], [True], MULTIPLIERS
    if arm == 'C':
        return [Candidate(ctx.first, c_words, None, dict(arm='C', words='train'))], [False, True], MULTIPLIERS
    pr = pairs(train, 1)
    if arm == 'D':
        data = make_data(W, pr, emb)
        z, table, found = last_vectors(ctx.first, data), table_of(emb, c_words), []
        for rank in args.ranks:
            for rate in args.rates:
                for steps in args.steps:
                    fit = fit_low_rank(ctx.first, z, data.target, table, ctx.deviation, rank, rate, steps, seed, batch=args.batch)
                    found.append(Candidate(ctx.first, c_words, (fit['B'], fit['A']),
                                           dict(arm='D', rank=rank, rate=rate, steps=steps, seconds=round(fit['seconds'], 2),
                                                positions=len(pr.rows), losses=fit['losses'])))
        return found, [False, True], MULTIPLIERS
    if arm in ('E', 'F'):
        if arm == 'E':
            data, words = make_data(W, pr, emb), c_words
        else:
            key = ('mix', seed, len(pr.rows))
            if key not in ctx.cache:
                ctx.cache[key] = mix_data(ctx.loaded, len(pr.rows), seed, emb)
            data, words = ctx.cache[key], ctx.mix_words
        table, found = table_of(emb, words), []
        for rate in args.whole_rates:
            for steps in args.steps:
                net, seconds, losses = fit_whole(ctx.first, data, table, ctx.deviation, rate, steps, seed, args.batch)
                found.append(Candidate(net, words, None, dict(arm=arm, rate=rate, steps=steps, seconds=round(seconds, 2),
                                                              positions=len(data.h), losses=losses)))
        return found, [False, True], MULTIPLIERS
    raise SystemExit(f'unknown arm {arm}')


def second_candidates(arm, cand, W, seed, ctx):
    """Arm X2: the second guesser trained for the chosen candidate of arm X, on the same train requests, pairs ahead by 2."""
    args, emb = ctx.args, ctx.embedding
    pr = pairs(W.part('train'), 2)
    if not len(pr.rows):
        return []
    data = make_data(W, pr, emb, use_next=True)
    z = last_vectors(cand.first, make_data(W, pr, emb))
    table, found = table_of(emb, cand.words), []
    rates = args.rates if arm == 'D' else args.whole_rates
    for rate in rates:
        for steps in args.steps:
            net, seconds, losses = fit_second(ctx.second, cand.first.scale, z, data, table, ctx.deviation, rate, steps, seed, args.batch)
            found.append(Candidate(cand.first, cand.words, cand.delta,
                                   dict(arm=arm + '2', rate=rate, steps=steps, seconds=round(seconds, 2),
                                        positions=len(pr.rows), losses=losses), net))
    return found


def evaluate(ctx, W, arm, seed, candidates, memories, mults):
    """Score every candidate on dev with each memory option and multiplier; test the best one if --part test.
    Returns (rows, best) with best = (dev tokens a step, row index, candidate, memory, multiplier)."""
    train, dev = W.part('train'), W.part('dev')
    rows, scores = [], []
    for cand in candidates:
        found = looks(cand.first, second_of(cand, ctx), gather(W, dev), ctx.embedding, cand.words, cand.delta)
        for memory in memories:
            for mult in mults:
                memo = None
                if memory:
                    memo = {}
                    remember(memo, train)
                results = walk(dev, found, cand.words, memo, LEAD * mult)
                tokens, steps = sum(r['tokens'] for r in results), sum(r['steps'] for r in results)
                setting = dict(cand.setting, memory=memory, mult=mult, seed=seed)
                rows.append(record(W, arm, seed, 'dev', setting, dev, found, cand.words, results))
                scores.append((tokens / steps if steps else 0.0, len(rows) - 1, cand, memory, mult))
    best = max(scores, key=lambda s: (s[0], -s[1]))
    rows[best[1]]['chosen'] = True
    if ctx.args.part == 'test':
        _, _, cand, memory, mult = best
        test = W.part('test')
        found = looks(cand.first, second_of(cand, ctx), gather(W, test), ctx.embedding, cand.words, cand.delta)
        memo = None
        if memory:
            memo = {}
            remember(memo, train + dev)
        results = walk(test, found, cand.words, memo, LEAD * mult)
        row = record(W, arm, seed, 'test', dict(cand.setting, memory=memory, mult=mult, seed=seed), test, found, cand.words, results)
        rows.append(dict(row, chosen=True))
    return rows, best


def sequence(ctx, seed):
    """Arm G: one whole guesser trained on each workload in turn (sorted name order), tested on all after every stage."""
    rows, net, words, args = [], ctx.first, ctx.mix_words, ctx.args
    table = table_of(ctx.embedding, words)
    rate = args.whole_rates[0]
    for stage, name in enumerate(ctx.names):
        W = ctx.loaded[name]
        pr = pairs(W.part('train'), 1)
        net, seconds, losses = fit_whole(net, make_data(W, pr, ctx.embedding), table, ctx.deviation, rate, args.steps[0], seed, args.batch)
        setting = dict(stage=stage, trained_on=name, steps=args.steps[0], rate=rate, seconds=round(seconds, 2), positions=len(pr.rows), seed=seed)
        for part in (('dev', 'test') if args.part == 'test' else ('dev',)):
            for other in ctx.names:
                V = ctx.loaded[other]
                texts = V.part(part)
                found = looks(net, ctx.second, gather(V, texts), ctx.embedding, words)
                results = walk(texts, found, words, None, LEAD)
                rows.append(record(V, 'G', seed, part, setting, texts, found, words, results))
        print(f'G seed {seed} stage {stage} trained on {name}: {seconds:.1f}s', flush=True)
    return rows


# ---- the gate and the report -------------------------------------------------------------------------------------------

def seed_mean(records, unseen=None):
    """Per request, the mean over seeds of tokens and steps: a dict for compare(). `unseen` True or False keeps only the
    requests whose pattern is, or is not, in test only."""
    kept = [[r for r in rec['requests'] if unseen is None or r.get('unseen', False) == unseen] for rec in records]
    return {key: np.mean([[r[key] for r in rows] for rows in kept], axis=0) for key in ('tokens', 'steps')}


def tokens_a_step(records):
    """Mean over seeds of total tokens over total steps."""
    return float(np.mean([sum(r['tokens'] for r in rec['requests']) / sum(r['steps'] for r in rec['requests']) for rec in records]))


def gate(records, part='dev', need=4, slack=1.03, floor=0.99, second=False):
    """The conditions of gate 1 of the MANIFEST over the chosen arms of each workload. Choice by dev; ratios on `part`, paired
    by request. `second` takes the arms whose second guesser was trained too (C2 to F2). A repeated run replaces its records."""
    latest = {}
    for rec in records:
        arm = rec['arm']
        if arm in ('C', 'D', 'E', 'F', 'C2', 'D2', 'E2', 'F2'):
            if arm.endswith('2') != second:
                continue
            arm = arm[0]
        if rec.get('chosen'):
            latest[rec['workload'], arm, rec['part'], rec['seed']] = rec
    chosen = {}
    for (name, arm, where, _), rec in latest.items():
        chosen.setdefault((name, arm, where), []).append(rec)
    names = sorted({key[0] for key in chosen})
    out = []
    for name in names:
        group = lambda arm, p: chosen.get((name, arm, p), [])
        dev = {arm: tokens_a_step(group(arm, 'dev')) for arm in ('A', 'B', 'C', 'D', 'E') if group(arm, 'dev')}
        if 'A' not in dev:
            continue
        ab = 'B' if 'B' in dev and dev['B'] > dev['A'] else 'A'
        cde = [arm for arm in ('C', 'D', 'E') if arm in dev]
        pick = max(cde, key=lambda arm: dev[arm]) if cde else None
        fallback = pick is None or dev[pick] <= dev['A']
        arm = 'A' if fallback else pick
        entry = dict(workload=name, dev=dev, selected=pick, fallback=fallback, arm=arm, ab=ab, part=part)
        entry['tokens_a_step'] = {a: tokens_a_step(group(a, part)) for a in ('A', 'B', 'C', 'D', 'E', 'F') if group(a, part)}
        if group(arm, part) and group(ab, part) and group('F', part):
            sel = seed_mean(group(arm, part))
            vs_ab = compare(sel, seed_mean(group(ab, part)), seed=0)
            vs_f = compare(sel, seed_mean(group('F', part)), seed=0)
            vs_a = compare(sel, seed_mean(group('A', part)), seed=0)
            entry.update(vs_ab=vs_ab, vs_f=vs_f, vs_a=vs_a)
            for label, unseen in (('seen', False), ('unseen', True)):
                own, other = seed_mean(group(arm, part), unseen), seed_mean(group(ab, part), unseen)
                if len(own['tokens']):
                    entry[label] = compare(own, other, seed=0)
            entry['new_patterns'] = 'unseen' not in entry or entry['unseen']['ratio'] >= 1
            entry['win'] = all(c['ratio'] >= slack and c['low'] > 1 for c in (vs_ab, vs_f)) and entry['new_patterns']
            entry['safe'] = vs_a['ratio'] >= floor
        else:
            entry['win'] = entry['safe'] = False
            entry['missing'] = True
        out.append(entry)
    wins = sum(e['win'] for e in out)
    cond1 = wins >= need
    cond2 = bool(out) and all(e['safe'] for e in out)
    return dict(workloads=out, wins=wins, need=need, condition1=cond1, condition2=cond2, passed=cond1 and cond2)


def report_text(records, part='dev', need=4, second=False):
    summary = gate(records, part, need, second=second)
    lines = [f'MANIFEST gate, part {part}, {len(summary["workloads"])} workloads']
    for e in summary['workloads']:
        lines.append(f'\n{e["workload"]}')
        for arm, value in e['tokens_a_step'].items():
            lines.append(f'  {arm:<3} {value:.3f} tokens a step on {part}')
        lines.append(f'  dev choice {e["selected"]} ({"fallback to A" if e["fallback"] else "kept"}); better of A/B on dev: {e["ab"]}')
        if e.get('missing'):
            lines.append('  missing arms: the gate needs chosen A, B, F and the selected arm on this part')
            continue
        for label, key in (('vs better of A/B', 'vs_ab'), ('  seen patterns', 'seen'), ('  unseen patterns', 'unseen'),
                           ('vs F', 'vs_f'), ('vs A (floor)', 'vs_a')):
            if key not in e:
                continue
            c = e[key]
            lines.append(f'  {label:<18} ratio {c["ratio"]:.4f}  95% [{c["low"]:.4f}, {c["high"]:.4f}]')
        lines.append(f'  wins gate 1: {"yes" if e["win"] else "no"}; gate 2 ok: {"yes" if e["safe"] else "no"}')
    lines.append('')
    lines.append(f'Gate 1 (>= 3% over better of A/B and over F, interval above 1, not slower on unseen patterns, on {need} workloads): '
                 f'{summary["wins"]} of {len(summary["workloads"])} -> {"PASS" if summary["condition1"] else "FAIL"}')
    lines.append(f'Gate 2 (after fallback, no workload more than 1% slower than A): '
                 f'{"PASS" if summary["condition2"] else "FAIL"}')
    lines.append(f'Overall: {"PASS" if summary["passed"] else "FAIL"}')
    return '\n'.join(lines)


def load_records(path):
    return json.load(open(path))['records'] if Path(path).exists() else []


def has_test(records, name, arm, seed):
    return any(r['part'] == 'test' and r['workload'] == name and r['arm'] == arm and r['seed'] == seed for r in records)


def chosen_setting(records, name, arm, seed):
    """The setting that an earlier run chose on dev for (workload, arm, seed)."""
    found = [r['setting'] for r in records if r.get('chosen') and (r['workload'], r['arm'], r['seed'], r['part']) == (name, arm, seed, 'dev')]
    if not found:
        raise SystemExit(f'--choices has no dev choice for {name} {arm} seed {seed}')
    return found[-1]


def only(ctx, setting):
    """ctx with grids that hold nothing but this setting."""
    args = argparse.Namespace(**vars(ctx.args))
    if 'rank' in setting:
        args.ranks = [setting['rank']]
    if 'steps' in setting:
        args.rates, args.whole_rates, args.steps = [setting['rate']], [setting['rate']], [setting['steps']]
    return argparse.Namespace(**dict(vars(ctx), args=args))


def save(path, args, records):
    meta = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items() if key != 'func'}
    tmp = f'{path}.tmp'
    with open(tmp, 'w') as file:
        json.dump(dict(args=meta, records=records), file)
    os.replace(tmp, path)


def line(name, arm, seed, rows, rate, seconds):
    chosen = [r for r in rows if r.get('chosen')][0]['setting']
    shown = {k: v for k, v in chosen.items() if k not in ('losses',)}
    return f'{name} {arm} seed {seed}: dev {rate:.3f} tokens a step, chosen {shown}, {seconds:.1f}s'


def study(args):
    root = Path(args.data)
    embedding, deviation = load_embedding(args.checkpoint)
    first, ranked = load_first(args.first)
    second = load_second(args.second)
    names = sorted(p.stem for p in root.glob('*.json') if Path(f'{root / p.stem}.npy').exists())
    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    wanted = args.only or names
    for name in wanted:
        if name not in names:
            raise SystemExit(f'no workload {name} in {root}')
    needs_all = 'F' in arms or 'G' in arms
    loaded = {name: Workload(root / name) for name in (names if needs_all else wanted)}
    mix_words = None
    if needs_all:
        count = Counter()
        for w in loaded.values():
            count.update(w.counts(w.part('train')))
        mix_words = word_list(count, ranked)
    ctx = argparse.Namespace(args=args, embedding=embedding, deviation=deviation, first=first, ranked=ranked, second=second,
                             loaded=loaded, names=names, mix_words=mix_words, cache={})
    out = Path(args.out)
    records, refused = load_records(out), []
    choices = load_records(args.choices) if args.choices else None
    if choices is not None and (args.second_arm or 'G' in arms):
        raise SystemExit('--choices is for the arms A to F without a second guesser')
    if args.resume and args.second_arm:
        raise SystemExit('--resume cannot skip an arm whose second guesser is still to be trained')
    for seed in args.seeds:
        for name in wanted:
            W = loaded[name]
            for arm in arms:
                if arm == 'G':
                    continue
                if args.resume and any(r.get('chosen') and (r['workload'], r['arm'], r['seed'], r['part']) == (name, arm, seed, args.part) for r in records):
                    print(f'{name} {arm} seed {seed}: already done', flush=True)
                    continue
                if args.part == 'test' and has_test(records, name, arm, seed):
                    refused.append((name, arm, seed))
                    print(f'REFUSED {name} {arm} seed {seed}: OUT.json already has a test record for it', flush=True)
                    continue
                start = time.time()
                setting = chosen_setting(choices, name, arm, seed) if choices is not None else None
                candidates, memories, mults = candidates_for(arm, W, seed, only(ctx, setting) if setting else ctx)
                if setting:
                    memories, mults = [setting['memory']], [setting['mult']]
                rows, best = evaluate(ctx, W, arm, seed, candidates, memories, mults)
                records.extend(rows)
                save(out, args, records)
                print(line(name, arm, seed, rows, best[0], time.time() - start), flush=True)
                if args.second_arm and arm in ('C', 'D', 'E', 'F'):
                    arm2 = arm + '2'
                    if args.part == 'test' and has_test(records, name, arm2, seed):
                        refused.append((name, arm2, seed))
                        print(f'REFUSED {name} {arm2} seed {seed}: OUT.json already has a test record for it', flush=True)
                        continue
                    start = time.time()
                    rows2, best2 = evaluate(ctx, W, arm2, seed, second_candidates(arm, best[2], W, seed, ctx), [False, True], MULTIPLIERS)
                    records.extend(rows2)
                    save(out, args, records)
                    print(line(name, arm2, seed, rows2, best2[0], time.time() - start), flush=True)
        if 'G' in arms:
            if args.part == 'test' and any(r['arm'] == 'G' and r['part'] == 'test' and r['seed'] == seed for r in records):
                refused.append(('all', 'G', seed))
                print(f'REFUSED G seed {seed}: OUT.json already has a test record for it', flush=True)
            else:
                records.extend(sequence(ctx, seed))
                save(out, args, records)
    print('wrote', out, len(records), 'records', flush=True)
    if refused:
        print(f'{len(refused)} combinations refused (test already recorded): {refused}', flush=True)
        raise SystemExit(2)


def report(args):
    records = load_records(args.out)
    print(report_text(records, args.part, args.need, args.second_arm))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    study_parser = commands.add_parser('study')
    study_parser.add_argument('data', type=Path)
    study_parser.add_argument('out', type=Path)
    study_parser.add_argument('--checkpoint', type=Path, required=True)
    study_parser.add_argument('--first', type=Path, required=True)
    study_parser.add_argument('--second', type=Path, required=True)
    study_parser.add_argument('--only', nargs='+')
    study_parser.add_argument('--arms', default='A,B,C,D,E,F,G')
    study_parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    study_parser.add_argument('--part', choices=('dev', 'test'), default='dev')
    study_parser.add_argument('--steps', nargs='+', type=int, default=[500])
    study_parser.add_argument('--ranks', nargs='+', type=int, default=[4, 8, 16])
    study_parser.add_argument('--rates', nargs='+', type=float, default=[1e-3], help='low-rank rates (arm D)')
    study_parser.add_argument('--whole-rates', nargs='+', type=float, default=[1e-4, 3e-4], help='whole-network rates (E, F, G, and second guessers)')
    study_parser.add_argument('--second-arm', action='store_true', help='also train the second guesser on the chosen C, D, E, F (arms C2, D2, E2, F2)')
    study_parser.add_argument('--batch', type=int, default=1024)
    study_parser.add_argument('--choices', type=Path, help='records of a dev run: train and test only the setting chosen there')
    study_parser.add_argument('--resume', action='store_true', help='skip what OUT.json already holds')
    study_parser.set_defaults(func=study)
    report_parser = commands.add_parser('report')
    report_parser.add_argument('out', type=Path)
    report_parser.add_argument('--part', choices=('dev', 'test'), default='dev')
    report_parser.add_argument('--need', type=int, default=4, help='workloads that must win gate 1')
    report_parser.add_argument('--second-arm', action='store_true', help='judge the arms whose second guesser was trained too')
    report_parser.set_defaults(func=report)
    from optimizer.serving import adapt_online
    adapt_online.add_commands(commands)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()

"""Online updates of the first guesser's word scores, and A, B, A sessions (MANIFEST 'Also measured').

  python -m optimizer.serving.adapt online DATA_DIR OUT.json --checkpoint DIR --first s3.pt --second t3.pt --streams W...
      [--etas E...] [--delays 1 16 request req10] [--rules soft sparse]
  python -m optimizer.serving.adapt sessions DATA_DIR OUT.json --checkpoint DIR --first s3.pt --second t3.pt --pairs A:B...
      [--eta E]

Only the word scores move. The first guesser's last vector z is computed once with the deployed network; the second
guesser stays deployed. Scores are scale * (out z) . table, so the soft rule keeps `out` (1,024 x 1,024) and the sparse
rule keeps W = scale * table @ out and moves its rows. An update computed from the weights visible at a block's start
becomes visible when the block ends; updates inside a block are summed. Learning is prequential: a request is scored,
then learned from.
"""
import copy
import time

import numpy as np
import torch

from optimizer.serving import adapt as base
from optimizer.serving.adapt import DEVICE, LEAD, WORDS, Net, first_vector, load_embedding, load_first, load_second, to_device

DELAYS = ('1', '16', 'request', 'req10')
RULES = ('soft', 'sparse')
ETAS = (1e-4, 1e-3, 1e-2)


class Stream:
    """Per-position arrays of a sequence of requests (in order): last vectors, scaled states, memory, the next
    position's scaled target, whether the next token is in the same text, and the next token."""

    def __init__(self, z, h, m, target, valid, next_tok, bounds):
        self.z, self.h, self.m, self.target, self.valid = z, h, m, target, valid
        self.next_tok, self.bounds, self.n = next_tok, bounds, len(next_tok)


def stream_of(workload, texts, first, embedding, deviation, batch=2048):
    """Stream of `texts` of one workload. The target of a position is the next position's state times the deviation."""
    h, m, tok = base.gather(workload, texts)
    n = len(tok)
    valid = np.zeros(n, dtype=bool)
    bounds, end = [], 0
    for text in texts:
        k = len(text.output)
        valid[end:end + k - 1] = True
        end += k
        bounds.append(end)
    next_tok = np.zeros(n, dtype=np.int64)
    next_tok[:-1] = tok[1:]
    h_next = np.zeros_like(h)
    h_next[:-1] = h[1:]
    zs = []
    with torch.no_grad():
        for a in range(0, n, batch):
            hb = to_device(h[a:a + batch]) / first.scale
            zs.append(first_vector(first.module, hb, embedding[torch.as_tensor(tok[a:a + batch])].float().to(DEVICE),
                                   to_device(m[a:a + batch])))
    z = torch.cat(zs) if zs else torch.zeros(0, base.WIDTH, device=DEVICE)
    return Stream(z=z, h=to_device(h) / first.scale, m=to_device(m), target=to_device(h_next) * deviation,
                  valid=torch.as_tensor(valid).to(DEVICE), next_tok=next_tok, bounds=bounds)


def blocks_of(stream, delay):
    """Spans of positions whose updates become visible together."""
    n, bounds = stream.n, stream.bounds
    starts = [0] + bounds[:-1]
    if delay == '1':
        return [(i, i + 1) for i in range(n)]
    if delay == '16':
        return [(a, min(a + 16, n)) for a in range(0, n, 16)]
    if delay == 'request':
        return list(zip(starts, bounds))
    if delay == 'req10':
        return [(starts[j], bounds[min(j + 10, len(bounds)) - 1]) for j in range(0, len(bounds), 10)]
    raise SystemExit(f'unknown delay {delay}')


class Learner:
    """The word scores for one word list. rule None is frozen; 'soft' and 'sparse' update as described above."""

    def __init__(self, first, second, words, embedding, deviation, rule=None, eta=0.0):
        self.first, self.second, self.words, self.rule, self.eta = first, second, list(words), rule, eta
        self.table = base.table_of(embedding, self.words)
        self.place = np.full(len(embedding), -1, dtype=np.int64)
        self.place[np.asarray(self.words)] = np.arange(len(self.words))
        self.scale = float(first.module.scale)
        self.out = first.module.out.weight.detach().clone()
        self.W = self.scale * (self.table @ self.out)

    def snapshot(self):
        """A frozen copy of the current weights."""
        frozen = copy.copy(self)
        frozen.rule, frozen.eta = None, 0.0
        frozen.out, frozen.W = self.out.clone(), self.W.clone()
        return frozen

    def _scores(self, z):
        if self.rule == 'sparse':
            return z @ self.W.T
        return self.scale * (z @ self.out.T) @ self.table.T

    def _looks(self, S, a, b, scores):
        """The looks of positions a..b from their scores (device tensors)."""
        top = scores.topk(2, dim=-1)
        best = top.indices[:, 0]
        ahead = self.second(S.h[a:b], S.m[a:b], self.table[best], S.z[a:b]) @ self.table.T
        return best, top.indices[:, 1], top.values[:, 0] - top.values[:, 1], ahead.argmax(-1)

    def learn(self, S, a, b, scores=None):
        """Update from positions a..b with the weights visible now (summed over the block). `scores` may be given."""
        if self.rule is None:
            return
        if scores is None:
            scores = self._scores(S.z[a:b])
        if self.rule == 'soft':
            P = scores.softmax(-1)
            Q = (S.target[a:b] @ self.table.T).softmax(-1)
            D = (P - Q) * S.valid[a:b, None].float()
            self.out -= self.eta * ((self.table.T @ D.T) @ S.z[a:b])
            return
        best = scores.argmax(-1)
        true = torch.as_tensor(self.place[S.next_tok[a:b]], device=DEVICE)
        mask = S.valid[a:b] & (true >= 0) & (best != true)
        if bool(mask.any()):
            z = self.eta * S.z[a:b][mask]
            self.W.index_add_(0, true[mask], z)
            self.W.index_add_(0, best[mask], -z)

    @torch.no_grad()
    def run(self, S, blocks, learn=True):
        """Looks for all positions, block by block; learns after each block when `learn`. Returns numpy arrays.
        The looks stay on the device until the end: one copy, not one per block."""
        parts = [[], [], [], []]
        for a, b in blocks:
            scores = self._scores(S.z[a:b])
            for slot, value in zip(parts, self._looks(S, a, b, scores)):
                slot.append(value)
            if learn:
                self.learn(S, a, b, scores)
        if not parts[0]:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64)
        best, other, lead, ahead = (torch.cat(slot).cpu() for slot in parts)
        return best.numpy(), other.numpy(), lead.double().numpy(), ahead.numpy()


def tokens_steps(texts, found, words):
    results = base.walk(texts, found, words, None)
    return dict(tokens=np.array([r['tokens'] for r in results], float), steps=np.array([r['steps'] for r in results], float),
                rows=base.request_rows(results))


def slice_found(found, a, b):
    return tuple(x[a:b] for x in found)


def offsets(texts):
    """Start position of each text in the stream, and the end of the whole."""
    starts, end = [], 0
    for text in texts:
        starts.append(end)
        end += len(text.output)
    return starts, end


def tune_and_report(ctx, name, W, rule, delay, args):
    """Choose eta on this stream's dev part (learning over train then dev), then report against the frozen guesser."""
    words = ctx.ranked[:WORDS]
    train, dev = W.part('train'), W.part('dev')
    texts = train + dev
    S = stream_of(W, texts, ctx.first, ctx.embedding, ctx.deviation)
    blocks = blocks_of(S, delay)
    starts, total = offsets(texts)
    dev_at = starts[len(train)] if dev else total
    scores, runs = {}, {}
    for eta in args.etas:
        runs[eta] = Learner(ctx.first, ctx.second, words, ctx.embedding, ctx.deviation, rule, eta).run(S, blocks)
        scores[eta] = tokens_steps(dev, slice_found(runs[eta], dev_at, total), words)
    eta = max(args.etas, key=lambda e: scores[e]['tokens'].sum() / scores[e]['steps'].sum())
    found = runs[eta]          # the run of the chosen eta, reused for the report
    frozen = Learner(ctx.first, ctx.second, words, ctx.embedding, ctx.deviation).run(S, [(0, S.n)], learn=False)
    half = len(train) // 2
    rows = []
    for segment, seg_texts, a, b in (('train_second_half', train[half:], starts[half] if train else 0, dev_at),
                                     ('dev', dev, dev_at, total)):
        if not seg_texts:
            continue
        online = tokens_steps(seg_texts, slice_found(found, a, b), words)
        frozen_seg = tokens_steps(seg_texts, slice_found(frozen, a, b), words)
        ratio = base.compare(online, frozen_seg, seed=0)
        rows.append(dict(stream=name, rule=rule, delay=delay, eta=eta, segment=segment, ratio=ratio,
                         online=online['rows'], frozen=frozen_seg['rows']))
    return rows, {e: round(float(scores[e]['tokens'].sum() / scores[e]['steps'].sum()), 4) for e in args.etas}


def online(ctx, args):
    """Records and printed lines for the online study of each stream."""
    records = []
    for name in args.streams:
        W = base.Workload(ctx.root / name)
        for rule in args.rules:
            for delay in args.delays:
                start = time.time()
                rows, grid = tune_and_report(ctx, name, W, rule, delay, args)
                records.extend(rows)
                for row in rows:
                    print(f'{name} {rule} delay {delay} {row["segment"]}: eta {row["eta"]} (dev grid {grid}), '
                          f'online over frozen {row["ratio"]["ratio"]:.4f} [{row["ratio"]["low"]:.4f}, {row["ratio"]["high"]:.4f}], '
                          f'{time.time() - start:.1f}s', flush=True)
    return records


# ---- A, B, A sessions ------------------------------------------------------------------------------------------

def make_profile(workload, ranked, size=WORDS):
    """A profile: its unigram counts from the train requests, and its word list (train tokens first, then the ranking)."""
    counts = workload.counts(workload.part('train'))
    words = base.word_list(counts, ranked, size)
    return dict(counts=counts, total=sum(counts.values()), words=words, wordset=set(words))


def unigram_log_likelihood(tokens, profile, vocab):
    """Log-likelihood under the profile's unigram counts; a token outside its word list counts half."""
    value = 0.0
    counts, total = profile['counts'], profile['total']
    for t in tokens:
        value += np.log((counts.get(t, 0) + 1) / (total + vocab))
        if t not in profile['wordset']:
            value += np.log(0.5)
    return value


def route(profiles, tokens, vocab):
    """The profile with the higher likelihood of the tokens (ties: the first in order)."""
    scores = {key: unigram_log_likelihood(tokens, p, vocab) for key, p in profiles.items()}
    return max(scores, key=lambda key: scores[key])


def split_phases(workload_a, workload_b):
    """Phases A, B, A: A's first third, B's first third, then A's second third (different requests from phase 1)."""
    a, b = workload_a.part('train'), workload_b.part('train')
    k, kb = len(a) // 3, len(b) // 3
    return [('A', workload_a, a[:k]), ('B', workload_b, b[:kb]), ('A', workload_a, a[k:2 * k])]


def learners_for(policy, profiles, ctx, eta):
    if policy == 'shared':
        return {'shared': Learner(ctx.first, ctx.second, ctx.ranked[:WORDS], ctx.embedding, ctx.deviation, 'soft', eta)}
    return {key: Learner(ctx.first, ctx.second, p['words'], ctx.embedding, ctx.deviation, 'soft', eta) for key, p in profiles.items()}


def keys_for(policy, name, prompt, output, profiles, vocab):
    """(profile used to score the request, profile that learns from it). The rule router scores by the prompt alone
    and learns from the whole request."""
    if policy == 'shared':
        return 'shared', 'shared'
    if policy == 'named':
        return name, name
    return route(profiles, prompt, vocab), route(profiles, prompt + output, vocab)


def serve(lr, workload, text, ctx, learn_lr=None):
    """Score one request with `lr` (its looks only); then `learn_lr` (default none) learns from it."""
    S = stream_of(workload, [text], ctx.first, ctx.embedding, ctx.deviation)
    found = lr.run(S, [(0, S.n)], learn=False)
    result = base.walk([text], found, lr.words, None)[0]
    if learn_lr is not None:
        learn_lr.learn(S, 0, S.n)
    return dict(tokens=result['tokens'], steps=result['steps'])


def run_session(policy, phases, profiles, ctx, eta):
    """Each request is scored, then learned from. Returns the per-request rows and the snapshot taken at the end of phase 1."""
    learners = learners_for(policy, profiles, ctx, eta)
    rows, snapshot = [], None
    for phase, (name, workload, texts) in enumerate(phases):
        if phase == 2 and snapshot is None:
            snapshot = {key: lr.snapshot() for key, lr in learners.items()}
        for text in texts:
            score_key, learn_key = keys_for(policy, name, text.prompt, text.output, profiles, ctx.vocab)
            result = serve(learners[score_key], workload, text, ctx, learners[learn_key])
            rows.append(dict(phase=phase, score=score_key, learn=learn_key, **result))
    return rows, snapshot


def run_frozen_phase3(policy, phases, profiles, snapshot, ctx):
    """Phase 3 requests with the snapshot of the end of phase 1 (no learning), routed as the policy routes them."""
    rows = []
    _, workload, texts = phases[2]
    for text in texts:
        score_key, _ = keys_for(policy, 'A', text.prompt, text.output, profiles, ctx.vocab)
        rows.append(serve(snapshot[score_key], workload, text, ctx))
    return rows


def arrays(rows):
    return dict(tokens=np.array([r['tokens'] for r in rows], float), steps=np.array([r['steps'] for r in rows], float))


def block_tps(rows, size=10):
    """Tokens a step over blocks of `size` requests."""
    return [sum(r['tokens'] for r in rows[a:a + size]) / max(1, sum(r['steps'] for r in rows[a:a + size]))
            for a in range(0, len(rows), size)]


def sessions(ctx, args):
    records = []
    for pair in args.pairs:
        name_a, name_b = pair.split(':')
        WA, WB = base.Workload(ctx.root / name_a), base.Workload(ctx.root / name_b)
        phases = split_phases(WA, WB)
        profiles = {'A': make_profile(WA, ctx.ranked), 'B': make_profile(WB, ctx.ranked)}
        for policy in ('named', 'rule', 'shared'):
            start = time.time()
            rows, snapshot = run_session(policy, phases, profiles, ctx, args.eta)
            phase3 = rows[-len(phases[2][2]):]
            main = arrays(phase3)
            against_phase1 = arrays(run_frozen_phase3(policy, phases, profiles, snapshot, ctx))
            frozen = arrays([serve(ctx.frozen_learner, WA, text, ctx) for text in phases[2][2]])
            comparison = {'phase3_vs_phase1': base.compare(main, against_phase1, seed=0),
                          'phase3_vs_frozen': base.compare(main, frozen, seed=0)}
            records.append(dict(kind='session', pair=pair, policy=policy, eta=args.eta, blocks=block_tps(rows),
                                requests=[{k: r[k] for k in ('phase', 'tokens', 'steps', 'score', 'learn')} for r in rows], **comparison))
            print(f'{pair} {policy}: phase 3 over end of phase 1 {comparison["phase3_vs_phase1"]["ratio"]:.4f} '
                  f'[{comparison["phase3_vs_phase1"]["low"]:.4f}, {comparison["phase3_vs_phase1"]["high"]:.4f}]; '
                  f'over frozen {comparison["phase3_vs_frozen"]["ratio"]:.4f} '
                  f'[{comparison["phase3_vs_frozen"]["low"]:.4f}, {comparison["phase3_vs_frozen"]["high"]:.4f}], '
                  f'{time.time() - start:.1f}s', flush=True)
    return records


def add_commands(commands):
    """Register the online and sessions commands on the adapt CLI."""
    online_parser = commands.add_parser('online')
    online_parser.add_argument('data')
    online_parser.add_argument('out')
    online_parser.add_argument('--checkpoint', required=True)
    online_parser.add_argument('--first', required=True)
    online_parser.add_argument('--second', required=True)
    online_parser.add_argument('--streams', nargs='+', required=True)
    online_parser.add_argument('--etas', nargs='+', type=float, default=list(ETAS))
    online_parser.add_argument('--delays', nargs='+', default=list(DELAYS), choices=DELAYS)
    online_parser.add_argument('--rules', nargs='+', default=list(RULES), choices=RULES)
    online_parser.set_defaults(func=run_online)
    session_parser = commands.add_parser('sessions')
    session_parser.add_argument('data')
    session_parser.add_argument('out')
    session_parser.add_argument('--checkpoint', required=True)
    session_parser.add_argument('--first', required=True)
    session_parser.add_argument('--second', required=True)
    session_parser.add_argument('--pairs', nargs='+', required=True, help='A:B, phases A, B, A')
    session_parser.add_argument('--eta', type=float, default=1e-3)
    session_parser.set_defaults(func=run_sessions)


def _context(args):
    from pathlib import Path
    from optimizer.serving import adapt
    embedding, deviation = load_embedding(args.checkpoint)
    first, ranked = load_first(args.first)
    second = load_second(args.second)
    ctx = type('Ctx', (), {})()
    ctx.root, ctx.embedding, ctx.deviation, ctx.first, ctx.ranked, ctx.second = Path(args.data), embedding, deviation, first, ranked, second
    ctx.vocab = len(embedding)
    ctx.frozen_learner = Learner(first, second, ranked[:WORDS], embedding, deviation)
    return ctx


def _save(args, records):
    import json
    import os
    from pathlib import Path
    meta = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items() if key != 'func'}
    tmp = f'{args.out}.tmp'
    with open(tmp, 'w') as file:
        json.dump(dict(args=meta, records=records), file)
    os.replace(tmp, args.out)


def run_online(args):
    ctx = _context(args)
    ctx.args = args
    args.etas = list(args.etas)
    records = online(ctx, args)
    _save(args, records)
    print('wrote', args.out, len(records), 'records', flush=True)


def run_sessions(args):
    ctx = _context(args)
    records = sessions(ctx, args)
    _save(args, records)
    print('wrote', args.out, len(records), 'records', flush=True)

"""Online word-score learning and A, B, A sessions (optimizer/serving/adapt_online.py) on synthetic data."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from optimizer.serving import adapt
from optimizer.serving import adapt_online as online
from optimizer.serving.ahead_train import Second
from optimizer.serving.stream_train import WIDTH, Guesser

D = adapt.DEVICE


def synthetic(seed=0, vocab=40, texts=((1, 2, 3, 4), (5, 6, 7), (8, 9, 10, 11, 12)), words=None):
    """A workload-like object with random states, texts over the given token ids, a first and second guesser, and a word list."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    total = sum(len(t) for t in texts)
    final = rng.standard_normal((total, WIDTH)).astype(np.float16)
    middle = rng.standard_normal((total, WIDTH)).astype(np.float16)
    items, start = [], 0
    for t in texts:
        items.append(adapt.Text('train', [0], list(t), slice(start, start + len(t))))
        start += len(t)
    workload = SimpleNamespace(final=final, middle=middle, name='synthetic', part=lambda name: items)
    first = adapt.Net(Guesser().to(D).eval().requires_grad_(False), 2.0)
    second = Second(None).to(D).eval().requires_grad_(False)
    embedding = torch.nn.functional.normalize(torch.randn(vocab, WIDTH), dim=-1)
    words = words or list(range(12))
    return workload, items, first, second, embedding, words


def cross_entropy(learner, stream):
    scores = learner._scores(stream.z)
    target = (stream.target @ learner.table.T).softmax(-1)
    per = -(target * scores.log_softmax(-1)).sum(-1)
    return float((per * stream.valid.float()).sum() / stream.valid.float().sum())


class BlocksTest(unittest.TestCase):
    def test_blocks_for_each_delay(self):
        stream = SimpleNamespace(n=10, bounds=[3, 7, 10])
        self.assertEqual(len(online.blocks_of(stream, '1')), 10)
        self.assertEqual(online.blocks_of(stream, '16'), [(0, 10)])
        self.assertEqual(online.blocks_of(stream, 'request'), [(0, 3), (3, 7), (7, 10)])
        self.assertEqual(online.blocks_of(stream, 'req10'), [(0, 10)])
        many = SimpleNamespace(n=25, bounds=list(range(1, 26)))
        spans = online.blocks_of(many, 'req10')
        self.assertEqual(spans, [(0, 10), (10, 20), (20, 25)])


class StreamTest(unittest.TestCase):
    def test_valid_positions_and_next_tokens_stay_inside_each_text(self):
        workload, items, first, _, embedding, _ = synthetic()     # texts of lengths 4, 3 and 5
        stream = online.stream_of(workload, items, first, embedding, 1.0)
        self.assertEqual(stream.n, 12)
        self.assertEqual(stream.valid.cpu().tolist(),
                         [True, True, True, False, True, True, False, True, True, True, True, False])
        self.assertEqual(stream.bounds, [4, 7, 12])
        self.assertEqual(stream.next_tok[:3].tolist(), [2, 3, 4])      # next tokens within the first text
        self.assertEqual(stream.next_tok[4:6].tolist(), [6, 7])        # and the second


class LearnerTest(unittest.TestCase):
    def test_soft_update_lowers_cross_entropy_on_the_same_positions(self):
        workload, items, first, second, embedding, words = synthetic()
        stream = online.stream_of(workload, items, first, embedding, 1.0)
        learner = online.Learner(first, second, words, embedding, 1.0, 'soft', eta=1e-4)
        before = cross_entropy(learner, stream)
        learner.learn(stream, 0, stream.n)
        after = cross_entropy(learner, stream)
        self.assertLess(after, before)

    def test_sparse_update_moves_the_true_row_towards_z_and_the_guess_away(self):
        workload, items, first, second, embedding, words = synthetic(seed=3)
        stream = online.stream_of(workload, items, first, embedding, 1.0)
        learner = online.Learner(first, second, words, embedding, 1.0, 'sparse', eta=0.5)
        scores = learner._scores(stream.z)
        best = scores.argmax(-1)
        place = learner.place
        chosen = None
        for i in range(stream.n):
            t = place[stream.next_tok[i]]
            if stream.valid[i] and t >= 0 and int(best[i]) != int(t):
                chosen = (i, int(t), int(best[i]))
                break
        self.assertIsNotNone(chosen)
        i, true, guess = chosen
        before = learner.W.clone()
        learner.learn(stream, i, i + 1)
        expected_true = before[true] + 0.5 * stream.z[i]
        self.assertTrue(torch.allclose(learner.W[true], expected_true, atol=1e-4))
        self.assertTrue(torch.allclose(learner.W[guess], before[guess] - 0.5 * stream.z[i], atol=1e-4))

    def test_updates_inside_a_block_are_not_visible_to_its_looks(self):
        workload, items, first, second, embedding, words = synthetic(seed=4)
        stream = online.stream_of(workload, items, first, embedding, 1.0)
        learner = online.Learner(first, second, words, embedding, 1.0, 'soft', eta=1e-2)
        frozen = online.Learner(first, second, words, embedding, 1.0).run(stream, [(0, stream.n)], learn=False)
        block = online.Learner(first, second, words, embedding, 1.0, 'soft', eta=1e-2).run(stream, [(0, stream.n)], learn=True)
        for a, b in zip(frozen, block):
            self.assertTrue(np.array_equal(a, b))
        sequential = online.Learner(first, second, words, embedding, 1.0, 'soft', eta=1e-2).run(stream, online.blocks_of(stream, '1'))
        self.assertFalse(np.array_equal(sequential[2], frozen[2]))

    def test_frozen_learner_never_changes(self):
        workload, items, first, second, embedding, words = synthetic(seed=5)
        stream = online.stream_of(workload, items, first, embedding, 1.0)
        learner = online.Learner(first, second, words, embedding, 1.0)
        out = learner.out.clone()
        learner.learn(stream, 0, stream.n)
        self.assertTrue(torch.equal(out, learner.out))


class SessionTest(unittest.TestCase):
    def test_phases_use_different_thirds_and_profiles_route_by_counts(self):
        class Fake:
            def __init__(self, texts):
                self.texts = texts

            def part(self, name):
                return self.texts

            def counts(self, texts):
                from collections import Counter
                count = Counter()
                for t in texts:
                    count.update(t.output)
                return count

        a = [adapt.Text('train', [0], [1, 1], slice(0, 2)) for _ in range(9)]
        b = [adapt.Text('train', [0], [2, 2], slice(0, 2)) for _ in range(6)]
        phases = online.split_phases(Fake(a), Fake(b))
        self.assertEqual([len(p[2]) for p in phases], [3, 2, 3])
        self.assertEqual([p[0] for p in phases], ['A', 'B', 'A'])
        self.assertIsNot(phases[0][2][0], phases[2][2][0])
        prof_a = dict(counts={1: 100}, total=100, words=[1], wordset={1})
        prof_b = dict(counts={2: 100}, total=100, words=[2], wordset={2})
        self.assertEqual(online.route({'A': prof_a, 'B': prof_b}, [1, 1, 1], 40), 'A')
        self.assertEqual(online.route({'A': prof_a, 'B': prof_b}, [2, 2], 40), 'B')

    def test_block_tps_over_blocks_of_ten_requests(self):
        rows = [dict(tokens=4, steps=2)] * 10 + [dict(tokens=2, steps=2)] * 10
        self.assertEqual(online.block_tps(rows), [2.0, 1.0])
        self.assertEqual(online.block_tps(rows[:15]), [2.0, 1.0 * 5 / 5])


if __name__ == '__main__':
    unittest.main()


class FakeWorkload:
    """Train requests only: enough of a Workload for make_profile, split_phases and stream_of."""

    def __init__(self, workload, texts):
        self.final, self.middle, self.texts = workload.final, workload.middle, texts

    def part(self, name):
        return self.texts

    def counts(self, texts):
        from collections import Counter
        count = Counter()
        for t in texts:
            count.update(t.output)
        return count


class RunSessionTest(unittest.TestCase):
    def test_each_policy_scores_every_request_once_and_snapshots_after_phase_one(self):
        base, items, first, second, embedding, _ = synthetic(seed=6, texts=tuple((i % 7 + 1, i % 5 + 2, i % 3 + 3, 4) for i in range(9)))
        A = FakeWorkload(base, items)
        B = FakeWorkload(base, items)
        phases = online.split_phases(A, B)
        ctx = SimpleNamespace(first=first, second=second, embedding=embedding, deviation=1.0, ranked=list(range(40)), vocab=40)
        profiles = {'A': online.make_profile(A, ctx.ranked, 20), 'B': online.make_profile(B, ctx.ranked, 20)}
        expected = sum(len(p[2]) for p in phases)
        for policy in ('named', 'rule', 'shared'):
            rows, snapshot = online.run_session(policy, phases, profiles, ctx, eta=1e-3)
            self.assertEqual(len(rows), expected)
            self.assertEqual({r['phase'] for r in rows}, {0, 1, 2})
            self.assertTrue(snapshot)
            self.assertTrue(all(r['steps'] >= 0 for r in rows))

    def test_block_sums_and_refusal_helper(self):
        from optimizer.serving import adapt
        records = [dict(workload='w', arm='E', part='test', seed=1)]
        self.assertTrue(adapt.has_test(records, 'w', 'E', 1))
        self.assertFalse(adapt.has_test(records, 'w', 'E', 2))
        self.assertFalse(adapt.has_test(records, 'w', 'D', 1))

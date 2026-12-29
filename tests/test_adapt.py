"""Workload adaptation (optimizer/serving/adapt.py) on synthetic data: no checkpoint, seconds to run."""
import json
import os
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch

from compiler.copied_guess import LONGEST, KEEP, MATCH, CopiedGuess, outcome, plan
from optimizer.serving import adapt
from optimizer.serving.guesser_export import three_lanes
from optimizer.serving.stream_train import WIDTH, Guesser


class OldCopiedGuess:
    """The class of compiler/copied_guess.py before the memory and longest arguments (copied from git HEAD)."""

    def __init__(self, text):
        self.text, self.last, self.network, self.copies = [], {}, 0.5, 0.5
        for token in text:
            self.add(token)

    def add(self, token):
        text = self.text
        for n in range(MATCH, min(LONGEST, len(text)) + 1):
            self.last[tuple(text[-n:])] = token
        text.append(token)

    def find(self, *then):
        end = [*self.text[-LONGEST:], *then]
        for n in range(min(LONGEST, len(end)), MATCH - 1, -1):
            found = self.last.get(tuple(end[-n:]))
            if found is not None:
                return found
        return None

    def score(self, network_right, copy_right):
        self.network = KEEP * self.network + (1 - KEEP) * network_right
        self.copies = KEEP * self.copies + (1 - KEEP) * copy_right

    @property
    def better(self):
        return self.copies > self.network


class Stub:
    """A guesser whose guess_two returns the looks given for the state's position (hidden[0] holds that position)."""

    def __init__(self, words, lead, looks_by_position):
        self.words, self.lead, self.middles, self.looks = words, lead, (), looks_by_position

    def guess_two(self, hidden, embedding, middle, words):
        return self.looks[int(hidden[0])]


def synthetic_text(rng, vocab=6, words=5):
    """A prompt, an output, and random looks for every output position, as walk and three_lanes need them."""
    prompt = [int(t) for t in rng.integers(0, vocab, rng.integers(1, 5))]
    output = [int(t) for t in rng.integers(0, vocab, rng.integers(2, 14))]
    n = len(output)
    looks = dict(best=rng.integers(0, words, n), other=rng.integers(0, words, n), lead=rng.integers(0, 5, n),
                 ahead=rng.integers(0, words, n))
    return prompt, output, looks


class WalkTest(unittest.TestCase):
    def test_walk_equals_three_lanes_step_for_step(self):
        rng = np.random.default_rng(0)
        vocab, word_ids, threshold = 6, [4, 0, 2, 5, 1], 2
        for copies in (False, True):
            for _ in range(60):
                prompt, output, looks = synthetic_text(rng, vocab, len(word_ids))
                n, P = len(output), len(prompt)
                # three_lanes reads picked[P-1:] as the text after the prompt, and stops one position before the end of picked.
                picked = [0] * (P - 1) + output + [-1]
                by_position = {P - 1 + k: (int(looks['best'][k]), int(looks['other'][k]), int(looks['lead'][k]), int(looks['ahead'][k]))
                               for k in range(n)}
                data = dict(prompt=np.array(prompt), picked=np.array(picked),
                            hidden=np.arange(len(picked), dtype=float)[:, None])
                guesser = Stub(word_ids, threshold, by_position)
                table = np.zeros((vocab, 1))
                copied = CopiedGuess(prompt) if copies else None
                expected = [(position - P, kept, kind, *sources)
                            for position, kept, kind, *sources in three_lanes(guesser, data, table, copied)]
                got = adapt.walk([adapt.Text('dev', prompt, output, slice(0, n))],
                                 (looks['best'], looks['other'], looks['lead'], looks['ahead']), word_ids, None,
                                 threshold=threshold, copies=copies)[0]['trace']
                self.assertEqual(got, expected)

    def test_walk_never_reads_tokens_it_has_not_seen(self):
        rng = np.random.default_rng(1)
        word_ids = [3, 1, 0, 2]
        for _ in range(40):
            prompt, output, looks = synthetic_text(rng, 4, len(word_ids))
            n = len(output)
            arrays = (looks['best'], looks['other'], looks['lead'], looks['ahead'])
            base = adapt.walk([adapt.Text('dev', prompt, output, slice(0, n))], arrays, word_ids, {}, threshold=2)[0]['trace']
            m = int(rng.integers(1, n))
            changed = list(output)
            changed[m:] = [int(t) for t in rng.integers(0, 4, n - m)]
            other = adapt.walk([adapt.Text('dev', prompt, changed, slice(0, n))], arrays, word_ids, {}, threshold=2)[0]['trace']
            # A decision at output position k uses the tokens up to k only, so every step starting before m is unchanged.
            before = {entry[0]: entry[1:] for entry in base if entry[0] < m}
            after = {entry[0]: entry[1:] for entry in other if entry[0] < m}
            for k in before:
                if k in after:
                    self.assertEqual(before[k][1:], after[k][1:], 'decision at %d read a later token' % k)
        # The first decision is made before any token of the output but the first is known.
        prompt, output, looks = synthetic_text(rng, 4, len(word_ids))
        arrays = (looks['best'], looks['other'], looks['lead'], looks['ahead'])
        first = adapt.walk([adapt.Text('dev', prompt, output, slice(0, len(output)))], arrays, word_ids, None, threshold=2)[0]['trace'][0]
        other_future = [output[0]] + [(t + 1) % 4 for t in output[1:]]
        again = adapt.walk([adapt.Text('dev', prompt, other_future, slice(0, len(output)))], arrays, word_ids, None, threshold=2)[0]['trace'][0]
        self.assertEqual(first[2:], again[2:])

    def test_memory_finds_a_copy_a_fresh_guess_does_not(self):
        memory = {}
        CopiedGuess([1, 2, 3, 4, 5], memory=memory, longest=8)
        shared = CopiedGuess([9, 1, 2], memory=memory, longest=8)
        self.assertEqual(shared.find(), 3)
        self.assertIsNone(CopiedGuess([9, 1, 2]).find())

    def test_default_copied_guess_is_unchanged(self):
        rng = np.random.default_rng(2)
        for _ in range(30):
            new, old = CopiedGuess([]), OldCopiedGuess([])
            for _ in range(300):
                token = int(rng.integers(0, 5))
                new.add(token)
                old.add(token)
                then = [int(t) for t in rng.integers(0, 5, rng.integers(0, 3))]
                self.assertEqual(new.find(*then), old.find(*then))
                if rng.random() < 0.3:
                    right, copy_right = bool(rng.integers(2)), bool(rng.integers(2))
                    new.score(right, copy_right)
                    old.score(right, copy_right)
                    self.assertEqual(new.better, old.better)
            self.assertEqual(new.text, old.text)
            new.enter()                            # what it had put off
            self.assertEqual(new.last, old.last)


class WordTest(unittest.TestCase):
    def test_word_list_has_no_duplicates_and_the_right_size_and_order(self):
        counts = {7: 5, 3: 9, 11: 1}
        ranked = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        words = adapt.word_list(counts, ranked, size=6)
        self.assertEqual(words, [3, 7, 11, 4, 5, 6])
        self.assertEqual(len(set(words)), len(words))
        self.assertEqual(len(adapt.word_list(counts, ranked, size=10)), 10)

    def test_low_rank_with_zero_b_gives_the_deployed_scores(self):
        torch.manual_seed(0)
        first = adapt.Net(Guesser().eval().requires_grad_(False), 2.0)
        z = torch.randn(7, WIDTH)
        table = torch.randn(20, WIDTH)
        A = torch.randn(4, WIDTH)
        plain = adapt.word_scores(first, z, table)
        separate = adapt.word_scores(first, z, table, (torch.zeros(WIDTH, 4), A))
        self.assertTrue(torch.allclose(plain, separate, atol=1e-4))

    def test_merging_b_a_into_out_gives_the_same_scores(self):
        torch.manual_seed(1)
        module = Guesser().eval().requires_grad_(False)
        first = adapt.Net(module, 2.0)
        z, table = torch.randn(7, WIDTH), torch.randn(20, WIDTH)
        B, A = torch.randn(WIDTH, 8) * 0.01, torch.randn(8, WIDTH) * 0.01
        separate = adapt.word_scores(first, z, table, (B, A))
        merged = Guesser().eval().requires_grad_(False)
        merged.load_state_dict(module.state_dict())
        with torch.no_grad():
            merged.out.weight += B @ A
        together = adapt.word_scores(adapt.Net(merged, 2.0), z, table)
        self.assertTrue(torch.allclose(separate, together, atol=1e-3))

    def test_fit_low_rank_moves_b_and_a(self):
        torch.manual_seed(2)
        D = adapt.DEVICE
        first = adapt.Net(Guesser().to(D).eval().requires_grad_(False), 2.0)
        z = torch.nn.functional.normalize(torch.randn(64, WIDTH), dim=-1).to(D)
        target = torch.randn(64, WIDTH).to(D)
        table = torch.nn.functional.normalize(torch.randn(30, WIDTH), dim=-1).to(D)
        fit = adapt.fit_low_rank(first, z, target, table, 1.0, rank=4, rate=1e-2, steps=8, seed=1, batch=32)
        self.assertGreater(float(fit['B'].abs().sum()), 0)
        self.assertEqual(tuple(fit['A'].shape), (4, WIDTH))


class CompareTest(unittest.TestCase):
    def test_equal_arms_give_an_interval_around_one(self):
        rng = np.random.default_rng(3)
        steps = rng.integers(20, 60, 80)
        tokens = steps * 2
        result = adapt.compare(dict(tokens=tokens, steps=steps), dict(tokens=tokens, steps=steps), seed=0)
        self.assertAlmostEqual(result['ratio'], 1.0)
        self.assertLessEqual(result['low'], 1.0)
        self.assertGreaterEqual(result['high'], 1.0)

    def test_a_clear_difference_excludes_one(self):
        rng = np.random.default_rng(4)
        steps = rng.integers(20, 60, 80)
        result = adapt.compare(dict(tokens=steps * 2.0, steps=steps), dict(tokens=steps * 1.5, steps=steps), seed=0)
        self.assertGreater(result['low'], 1.0)
        self.assertAlmostEqual(result['ratio'], 2.0 / 1.5, places=6)


class DataTest(unittest.TestCase):
    def test_train_dev_and_test_texts_never_mix(self):
        rng = np.random.default_rng(5)
        rows, states = [], []
        for part in ('train', 'dev', 'test', 'train', 'dev'):
            n = int(rng.integers(3, 8))
            rows.append(dict(task='t', source='s', subject='x', part=part, request='r', prompt=[1, 2], output=[int(t) for t in rng.integers(0, 9, n)]))
            states.append(rng.standard_normal((n, WIDTH)).astype(np.float16))
        with tempfile.TemporaryDirectory() as root:
            stem = os.path.join(root, 'mixed')
            with open(stem + '.json', 'w') as file:
                json.dump(rows, file)
            np.save(stem + '.npy', np.concatenate(states))
            np.save(stem + '-21.npy', np.concatenate(states))
            workload = adapt.Workload(stem)
            parts = {name: workload.part(name) for name in adapt.PARTS}
            self.assertEqual(sum(len(v) for v in parts.values()), len(rows))
            for name, texts in parts.items():
                self.assertTrue(all(text.part == name for text in texts))
            train_rows = set(np.concatenate([np.arange(t.span.start, t.span.stop) for t in parts['train']]))
            dev_rows = set(np.concatenate([np.arange(t.span.start, t.span.stop) for t in parts['dev']]))
            self.assertFalse(train_rows & dev_rows)
            pr = adapt.pairs(parts['train'], 1)
            self.assertTrue(set(pr.rows.tolist()) <= train_rows)
            self.assertTrue(set(pr.target.tolist()) <= train_rows)


class LooksTest(unittest.TestCase):
    def test_looks_return_aligned_arrays_and_the_second_guess_is_a_word_index(self):
        torch.manual_seed(3)
        D = adapt.DEVICE
        first = adapt.Net(Guesser().to(D).eval().requires_grad_(False), 2.0)
        second = adapt.Second(None).to(D).eval().requires_grad_(False)
        embedding = torch.nn.functional.normalize(torch.randn(50, WIDTH), dim=-1)
        words = [4, 9, 1, 30, 22]
        h = np.random.default_rng(0).standard_normal((6, WIDTH)).astype(np.float16)
        m = np.random.default_rng(1).standard_normal((6, WIDTH)).astype(np.float16)
        tokens = np.array([0, 4, 9, 1, 30, 2])
        best, other, lead, ahead = adapt.looks(first, second, (h, m, tokens), embedding, words, batch=4)
        self.assertEqual(len(best), 6)
        self.assertTrue(((0 <= ahead) & (ahead < len(words))).all())
        self.assertTrue((lead >= 0).all())


def fake_record(name, arm, part, tps, seed, chosen=True, requests=20, steps=10):
    """A record whose requests have tokens steps * tps, with a small deterministic wobble so intervals are not empty."""
    rows = []
    for i in range(requests):
        wobble = 1 + 0.03 * np.sin(i + seed)
        rows.append(dict(tokens=steps * tps * wobble, steps=steps, chains=0, forks=0, kept=[0, 0, 0]))
    record = dict(workload=name, arm=arm, seed=seed, part=part, setting={}, requests=rows)
    if chosen:
        record['chosen'] = True
    return record


def gate_records():
    """Three workloads with a known answer: 'pass' clearly beats A, B and F; 'fail' beats A but ties F;
    'fallback' has its best C-to-E arm below A on dev, so it falls back to A and cannot pass."""
    spec = {
        'pass': dict(dev=dict(A=2.0, B=1.9, C=2.4, D=2.1, E=2.0, F=2.0), test=dict(A=2.0, B=1.9, C=2.4, F=2.0)),
        'fail': dict(dev=dict(A=2.0, B=2.0, C=2.1, D=2.2, E=2.0, F=2.1), test=dict(A=2.0, B=2.0, D=2.1, F=2.1)),
        'fallback': dict(dev=dict(A=2.0, B=1.95, C=1.9, D=1.8, E=1.95, F=2.0), test=dict(A=2.0, B=1.95, C=1.9, F=2.0)),
    }
    records = []
    for name, parts in spec.items():
        for part, arms in parts.items():
            for arm, tps in arms.items():
                for seed in (1, 2):
                    records.append(fake_record(name, arm, part, tps, seed))
    return records


class GateTest(unittest.TestCase):
    def test_known_answer_one_pass_one_fail_one_fallback(self):
        summary = adapt.gate(gate_records(), part='test', need=1)
        by_name = {e['workload']: e for e in summary['workloads']}
        self.assertTrue(by_name['pass']['win'])
        self.assertAlmostEqual(by_name['pass']['vs_f']['ratio'], 1.2, places=2)
        self.assertGreater(by_name['pass']['vs_ab']['low'], 1.0)
        self.assertFalse(by_name['fail']['win'])
        self.assertEqual(by_name['fail']['selected'], 'D')
        self.assertFalse(by_name['fail']['fallback'])
        self.assertAlmostEqual(by_name['fail']['vs_f']['ratio'], 1.0, places=6)
        self.assertTrue(by_name['fallback']['fallback'])
        self.assertEqual(by_name['fallback']['arm'], 'A')
        self.assertFalse(by_name['fallback']['win'])
        self.assertEqual(summary['wins'], 1)
        self.assertTrue(summary['condition1'] and summary['condition2'] and summary['passed'])

    def test_four_wins_needed_so_one_win_fails_gate_one(self):
        summary = adapt.gate(gate_records(), part='test', need=4)
        self.assertFalse(summary['condition1'])
        self.assertFalse(summary['passed'])
        self.assertIn('FAIL', adapt.report_text(gate_records(), 'test', need=4))

    def test_gate_two_fails_when_selected_arm_is_more_than_one_percent_slower_than_a(self):
        records = gate_records() + [fake_record('slow', 'A', 'dev', 2.0, 1), fake_record('slow', 'B', 'dev', 1.9, 1),
                                    fake_record('slow', 'C', 'dev', 2.1, 1), fake_record('slow', 'F', 'dev', 2.0, 1),
                                    fake_record('slow', 'A', 'test', 2.0, 1), fake_record('slow', 'B', 'test', 1.9, 1),
                                    fake_record('slow', 'C', 'test', 1.96, 1), fake_record('slow', 'F', 'test', 2.0, 1)]
        summary = adapt.gate(records, part='test', need=1)
        slow = {e['workload']: e for e in summary['workloads']}['slow']
        self.assertEqual(slow['selected'], 'C')
        self.assertFalse(slow['safe'])
        self.assertFalse(summary['condition2'])

    def test_report_lists_each_workload_and_the_verdict(self):
        text = adapt.report_text(gate_records(), 'test', need=1)
        for word in ('pass', 'fail', 'fallback', 'fallback to A', 'Gate 1', 'Gate 2', 'Overall: PASS'):
            self.assertIn(word, text)


class UnseenPatternsTest(unittest.TestCase):
    def records(self, unseen_tps):
        """C is far better than A, B and F on seen patterns, and has `unseen_tps` on the unseen half (the others: 2.0)."""
        records = []
        for part in ('dev', 'test'):
            for arm, tps in dict(A=2.0, B=2.0, C=3.0, F=2.0).items():
                record = fake_record('w', arm, part, tps, 1)
                for i, r in enumerate(record['requests']):
                    r['unseen'] = part == 'test' and i % 2 == 1
                    if arm == 'C' and r['unseen']:
                        r['tokens'] *= unseen_tps / 3.0
                records.append(record)
        return records

    def test_a_gain_on_seen_patterns_only_does_not_count(self):
        entry, = adapt.gate(self.records(1.9), part='test', need=1)['workloads']
        self.assertGreater(entry['vs_ab']['ratio'], 1.03)
        self.assertGreater(entry['seen']['ratio'], 1.4)
        self.assertLess(entry['unseen']['ratio'], 1)
        self.assertFalse(entry['win'])

    def test_a_gain_on_both_counts(self):
        entry, = adapt.gate(self.records(2.2), part='test', need=1)['workloads']
        self.assertTrue(entry['win'])
        self.assertIn('unseen patterns', adapt.report_text(self.records(2.2), 'test', need=1))


class ArmsTest(unittest.TestCase):
    def test_b_chooses_its_threshold_like_the_trained_arms_and_a_stays_as_deployed(self):
        workload = unittest.mock.Mock()
        workload.part.return_value, workload.counts.return_value = [], {}
        ctx = unittest.mock.Mock(ranked=list(range(adapt.WORDS + 5)))
        self.assertEqual(adapt.candidates_for('A', workload, 1, ctx)[1:], ([False], [1.0]))
        self.assertEqual(adapt.candidates_for('B', workload, 1, ctx)[1:], ([True], adapt.MULTIPLIERS))
        self.assertEqual(adapt.candidates_for('C', workload, 1, ctx)[1:], ([False, True], adapt.MULTIPLIERS))

    def test_the_report_keeps_the_arms_with_a_second_guesser_apart_and_the_latest_run(self):
        records = gate_records() + [fake_record('pass', arm, part, tps, seed) for part in ('dev', 'test') for seed in (1, 2)
                                    for arm, tps in (('C2', 2.8), ('F2', 2.1))]
        plain = {e['workload']: e for e in adapt.gate(records, 'test', 1)['workloads']}['pass']
        second = {e['workload']: e for e in adapt.gate(records, 'test', 1, second=True)['workloads']}['pass']
        self.assertAlmostEqual(plain['vs_f']['ratio'], 1.2, places=2)
        self.assertAlmostEqual(second['vs_f']['ratio'], 2.8 / 2.1, places=2)
        again = {e['workload']: e for e in adapt.gate(records + gate_records(), 'test', 1)['workloads']}['pass']
        self.assertEqual(plain['tokens_a_step'], again['tokens_a_step'])


class ChoicesTest(unittest.TestCase):
    def test_only_the_setting_chosen_on_dev_is_left(self):
        def dev(arm, seed, chosen=True, **setting):
            return dict(workload='w', arm=arm, seed=seed, part='dev', chosen=chosen, setting=setting)
        records = [dev('D', 1, rank=4, rate=1e-3, steps=300, memory=True, mult=2.0), dev('D', 1, False, rank=8, rate=3e-3, steps=9, memory=False, mult=1.0),
                   dev('E', 1, rate=3e-4, steps=1000, memory=True, mult=1.0)]
        ctx = adapt.argparse.Namespace(args=adapt.argparse.Namespace(ranks=[4, 8], rates=[1, 2], whole_rates=[3, 4], steps=[5, 6]), cache={})
        low = adapt.only(ctx, adapt.chosen_setting(records, 'w', 'D', 1))
        self.assertEqual((low.args.ranks, low.args.rates, low.args.steps), ([4], [1e-3], [300]))
        whole = adapt.only(ctx, adapt.chosen_setting(records, 'w', 'E', 1))
        self.assertEqual((whole.args.whole_rates, whole.args.steps), ([3e-4], [1000]))
        self.assertIs(low.cache, ctx.cache)
        self.assertEqual(ctx.args.steps, [5, 6])
        with self.assertRaises(SystemExit):
            adapt.chosen_setting(records, 'w', 'D', 2)


class MetricsTest(unittest.TestCase):
    def test_metrics_of_a_known_text(self):
        text = adapt.Text('dev', [0], [5, 6, 7], slice(0, 3))
        words = [5, 6, 9]
        best = np.array([1, 0, 0])        # position 0 guesses 6 (right); position 1 guesses 5 (wrong)
        other = np.array([0, 2, 0])       # runner-up of 0 is 5 (wrong); of 1 is 9 (wrong)
        lead = np.zeros(3)
        ahead = np.array([0, 0, 0])       # second guess after the right first at 0 is 5, not 7
        results = [dict(chains=1, forks=2)]
        m = adapt.prediction_metrics([text], (best, other, lead, ahead), words, results)
        self.assertEqual(m['positions'], 2)
        self.assertAlmostEqual(m['outside'], 0.5)            # 7 is not in the list
        self.assertAlmostEqual(m['first'], 0.5)              # only position 0 guesses its next right
        self.assertAlmostEqual(m['runner_up'], 0.0)
        self.assertEqual(m['second_base'], 1)
        self.assertAlmostEqual(m['second_given_first'], 0.0)
        self.assertEqual((m['chains'], m['forks']), (1, 2))


class SecondTest(unittest.TestCase):
    def test_second_candidate_runs_looks_with_its_own_network(self):
        torch.manual_seed(7)
        D = adapt.DEVICE
        first = adapt.Net(Guesser().to(D).eval().requires_grad_(False), 2.0)
        second = Second(None).to(D).eval().requires_grad_(False)
        net = Second(None).to(D).eval().requires_grad_(False)
        words = [1, 2, 3, 4]
        embedding = torch.nn.functional.normalize(torch.randn(10, WIDTH), dim=-1)
        h = np.random.default_rng(0).standard_normal((4, WIDTH)).astype(np.float16)
        m = np.random.default_rng(1).standard_normal((4, WIDTH)).astype(np.float16)
        tokens = np.array([1, 2, 3, 4])
        cand = adapt.Candidate(first, words, None, {}, net)
        base_look = adapt.looks(first, second, (h, m, tokens), embedding, words)
        own_look = adapt.looks(first, adapt.second_of(cand, SimpleNamespace(second=second)), (h, m, tokens), embedding, words)
        self.assertEqual(len(own_look), 4)
        self.assertEqual(len(base_look[3]), 4)
        self.assertIs(adapt.second_of(cand, SimpleNamespace(second=second)), net)


from types import SimpleNamespace
from optimizer.serving.ahead_train import Second


if __name__ == '__main__':
    unittest.main()

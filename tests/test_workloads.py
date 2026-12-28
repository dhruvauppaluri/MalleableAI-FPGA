import argparse
import json
import os
import random
import re
import tempfile
import unittest

import numpy as np

from optimizer.serving import workloads
from optimizer.serving.own_texts import FIELDS
from optimizer.serving.stream_train import Texts
from optimizer.serving.workload_facts import FACTS


def args(requests=60, seed=7):
    return argparse.Namespace(requests=requests, seed=seed)


class PartTest(unittest.TestCase):
    def test_part_of_is_deterministic_and_disjoint_with_shares(self):
        for name in workloads.WORKLOADS:
            first = {s: workloads.part_of(name, s) for s in FIELDS}
            self.assertEqual(first, {s: workloads.part_of(name, s) for s in FIELDS})
            counts = {p: sum(v == p for v in first.values()) for p in ('train', 'dev', 'test')}
            self.assertEqual(sum(counts.values()), len(FIELDS))
            self.assertEqual(counts['train'], round(len(FIELDS) * 0.6))
            self.assertEqual(counts['dev'], 11)
            self.assertEqual(counts['test'], 17)

    def test_workloads_rank_subjects_differently(self):
        self.assertNotEqual(workloads.subject_parts('python'), workloads.subject_parts('code'))

    def test_quotas_add_up(self):
        self.assertEqual(workloads.quotas(400), dict(train=240, dev=60, test=100))
        self.assertEqual(sum(workloads.quotas(20).values()), 20)


class PatternTest(unittest.TestCase):
    def test_every_workload_has_thirty_patterns_split_twenty_ten(self):
        for name in workloads.WORKLOADS:
            seen, unseen = workloads.pattern_split(name)
            self.assertEqual(len(workloads.PATTERNS[name]), 30)
            self.assertEqual(len(unseen), 10)
            self.assertEqual(sorted(seen + unseen), list(range(30)))
            self.assertEqual(workloads.pattern_split(name), (seen, unseen))

    def test_all_fillings_are_complete(self):
        rng = random.Random(1)
        for name in workloads.WORKLOADS:
            for index in range(30):
                for subject in FIELDS:
                    text = workloads.fill(name, index, subject, rng)
                    self.assertIsNone(re.search(r'\{\w+\}', text), (name, index, subject))  # no placeholder left; code braces are doubled in the pattern
                    self.assertIsNone(re.search(r'[^\n ]  ', text), (name, index, subject))  # indentation of code is allowed
                    self.assertTrue(text.strip(), (name, index, subject))

    def test_fillings_are_deterministic_by_seed(self):
        self.assertEqual(workloads.fill('python', 3, 'farming', random.Random(5)), workloads.fill('python', 3, 'farming', random.Random(5)))

    def test_facts_cover_every_subject(self):
        self.assertEqual(set(FACTS), set(FIELDS))
        for subject, f in FACTS.items():
            self.assertEqual(len(f['fields']), 3)
            self.assertEqual(len(f['texts']), 2)
            self.assertEqual(len(f['de']), 6)
            self.assertEqual(len(f['zh']), 6)


class InterleaveTest(unittest.TestCase):
    def test_goes_round_the_subjects(self):
        pools = {'a': ['a1', 'a2', 'a3'], 'b': ['b1', 'b2'], 'c': ['c1']}
        got = workloads.interleave(pools, ['b', 'a', 'c'], 6)
        self.assertEqual([s for s, _ in got], ['b', 'a', 'c', 'b', 'a', 'a'])
        self.assertEqual([t for _, t in got], ['b1', 'a1', 'c1', 'b2', 'a2', 'a3'])

    def test_stops_at_quota_and_when_pools_run_out(self):
        self.assertEqual(workloads.interleave({'a': ['a1'], 'b': []}, ['a', 'b'], 5), [('a', 'a1')])
        self.assertEqual(len(workloads.interleave({'a': ['x', 'y', 'z']}, ['a'], 2)), 2)


class RequestsTest(unittest.TestCase):
    def test_seen_and_unseen_never_mix_in_train_or_dev(self):
        for name in workloads.WORKLOADS:
            _, unseen = workloads.pattern_split(name)
            items = workloads.requests_for(name, args(), lambda text: True, dict(candidates=0, dropped=0))
            for item in items:
                self.assertEqual(item['unseen'], item['pattern'] in unseen)
                if item['part'] != 'test':
                    self.assertFalse(item['unseen'])

    def test_patterns_and_subjects_are_balanced(self):
        for name in workloads.WORKLOADS:
            seen, unseen = workloads.pattern_split(name)
            items = workloads.requests_for(name, args(requests=400), lambda text: True, dict(candidates=0, dropped=0))
            for part in ('train', 'dev', 'test'):
                rows = [i for i in items if i['part'] == part]
                for allowed, flag in ((seen, False), (unseen, True)):
                    if flag and part != 'test':
                        continue
                    counts = [sum(i['pattern'] == k and i['unseen'] == flag for i in rows) for k in allowed]
                    self.assertLessEqual(max(counts) - min(counts), 1, (name, part, counts))
                by_subject = [sum(i['subject'] == s for i in rows) for s in {i['subject'] for i in rows}]
                self.assertLessEqual(max(by_subject) - min(by_subject), 1, (name, part))

    def test_json_texts_have_two_to_five_sentences(self):
        rng = random.Random(2)
        for subject in FIELDS:
            text = workloads.values('json', subject, rng)['text']
            self.assertIn(len(re.findall(r'\.(?: |$)', text)), range(2, 6), text)

    def test_test_part_uses_half_seen_and_half_unseen(self):
        items = workloads.requests_for('python', args(requests=400), lambda text: True, dict(candidates=0, dropped=0))
        test = [i for i in items if i['part'] == 'test']
        unseen = sum(i['unseen'] for i in test)
        self.assertEqual(len(test), workloads.quotas(400)['test'])
        self.assertLessEqual(abs(unseen - len(test) / 2), len(test) * 0.1)

    def test_subjects_never_cross_parts(self):
        items = workloads.requests_for('code', args(), lambda text: True, dict(candidates=0, dropped=0))
        for item in items:
            self.assertEqual(workloads.part_of('code', item['subject']), item['part'])

    def test_rows_are_in_time_order_and_deterministic(self):
        first = workloads.requests_for('maths', args(), lambda text: True, dict(candidates=0, dropped=0))
        self.assertEqual(first, workloads.requests_for('maths', args(), lambda text: True, dict(candidates=0, dropped=0)))
        parts = [item['part'] for item in first]
        self.assertEqual(parts, sorted(parts, key=lambda p: workloads.PART_ORDER[p]))

    def test_requests_are_unique_when_filter_repeats_are_removed(self):
        keep = workloads.make_filter([], [])
        items = workloads.requests_for('questions', args(requests=120), keep, dict(candidates=0, dropped=0))
        self.assertEqual(len({i['request'] for i in items}), len(items))


class TimeOrderTest(unittest.TestCase):
    def test_train_then_dev_then_test(self):
        parts = ['test', 'train', 'dev', 'train', 'test', 'dev']
        rows = [workloads.row('python', p, 'x', 'r', [1], [2], 0, False) for p in parts]
        self.assertEqual([r['part'] for r in workloads.in_time_order(rows)], ['train', 'train', 'dev', 'dev', 'test', 'test'])


class RowTest(unittest.TestCase):
    KEYS = {'task', 'source', 'subject', 'part', 'request', 'prompt', 'output', 'pattern', 'unseen'}

    def test_rows_have_all_fields_and_load_with_texts(self):
        rows = [workloads.row('german', 'train', 'farming', 'Hallo', [1, 2, 3], [4, 5], 2, False),
                workloads.row('german', 'dev', 'cooking', 'Danke', [7], [8, 9, 10], 5, False)]
        self.assertTrue(all(set(r) == self.KEYS for r in rows))
        self.assertEqual(rows[0]['source'], 'german farming')
        with tempfile.TemporaryDirectory() as d:
            stem = os.path.join(d, 'german')
            with open(stem + '.json', 'w') as file:
                json.dump(rows, file)
            n = sum(len(r['output']) for r in rows)
            np.save(stem + '.npy', np.zeros((n, 4), np.float16))
            np.save(stem + '-21.npy', np.zeros((n, 4), np.float16))
            texts = Texts(stem)
            self.assertEqual(texts.token.tolist(), [4, 5, 8, 9, 10])
            self.assertEqual(texts.last.tolist(), [False, True, False, False, True])

    def test_filter_is_used_without_avoid_files(self):
        keep = workloads.make_filter([], [])
        self.assertTrue(keep('Write a Python function that reverses a list.'))
        self.assertFalse(keep('Write a Python function that reverses a list.'))


if __name__ == '__main__':
    unittest.main()

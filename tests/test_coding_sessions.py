"""Coding sessions (optimizer/serving/coding_sessions.py): requests, chat prompts and scoring on synthetic data. No checkpoint."""
import ast
from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np

from compiler.copied_guess import CopiedGuess
from optimizer.serving import adapt, coding_sessions as cs
from optimizer.serving.workloads import user


class FakeTokenizer:
    """Character codes as token ids: enough to check how the prompt pieces nest."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])


class RequestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = cs.build_items(1)
        cls.sessions = {}
        for item in cls.items:
            cls.sessions.setdefault(item['session'], []).append(item)

    def test_deterministic(self):
        self.assertEqual(self.items, cs.build_items(1))

    def test_twelve_sessions_of_sixteen_items(self):
        self.assertEqual(sorted(self.sessions), list(range(12)))
        for index, items in self.sessions.items():
            self.assertEqual(len(items), 16, index)
            self.assertEqual(sorted({i['function'] for i in items}), [0, 1, 2, 3])
            for function in range(4):
                self.assertEqual(sorted(i['turn'] for i in items if i['function'] == function), [0, 1, 2, 3])

    def test_no_wording_twice_in_a_session(self):
        for index, items in self.sessions.items():
            wordings = [i['wording'] for i in items]
            self.assertEqual(len(set(wordings)), 16, index)
            self.assertTrue(all(i['wording'] in cs.FIRST for i in items if i['turn'] == 0), index)
            self.assertTrue(all(i['wording'] in cs.FOLLOW for i in items if i['turn'] > 0), index)

    def test_one_file_per_session_and_six_of_each_source(self):
        files = {index: {i['file'] for i in items} for index, items in self.sessions.items()}
        for index, names in files.items():
            self.assertEqual(len(names), 1, index)
        counts = Counter(items[0]['source'] for items in self.sessions.values())
        self.assertEqual(counts, Counter(repo=6, packages=6))
        for items in self.sessions.values():
            if items[0]['source'] == 'repo':
                self.assertTrue(items[0]['file'].startswith(cs.REPO_DIRS), items[0]['file'])
                self.assertNotEqual(items[0]['file'], 'optimizer/serving/coding_sessions.py')
            else:
                self.assertTrue(items[0]['file'].startswith('site-packages/'), items[0]['file'])
                self.assertNotIn('..', items[0]['file'])
                self.assertFalse(items[0]['file'].startswith('/'))

    def test_packages_distinct_and_allowed(self):
        tops = []
        for items in self.sessions.values():
            if items[0]['source'] == 'packages':
                head = items[0]['file'].split('/')[1]
                tops.append(head[:-3] if head.endswith('.py') else head)
        self.assertEqual(len(tops), len(set(tops)))
        self.assertFalse(set(tops) & cs.SITE_SKIP)

    def test_code_parses_and_sizes(self):
        for item in self.items:
            code = item['code']
            ast.parse(code)
            self.assertTrue(8 <= len(code.splitlines()) <= 45, item['name'])
            self.assertTrue(300 <= len(code) <= 2200, item['name'])
            self.assertTrue(code.isascii(), item['name'])
            self.assertFalse(item['name'].split('.')[-1].startswith('test'))
            self.assertIn(f'def {item["name"].split(".")[-1]}', code)

    def test_request_text_and_prompts(self):
        item = self.items[0]
        self.assertTrue(cs.request_text(item, True).endswith('\n```'))
        self.assertEqual(cs.request_text(item, False), item['wording'])


class ChatPromptTests(unittest.TestCase):
    def test_nesting(self):
        tok, end = FakeTokenizer(), 7
        history = [('hi', [1000, 2000, end])]
        ids = cs.chat_ids(tok, history, 'q', end)
        expected = cs.user_ids(tok, 'hi') + cs.assistant_ids(tok, [1000, 2000, end], end) + list(user(tok, 'q'))
        self.assertEqual(ids, expected)
        self.assertEqual(ids.count(1000), 1)
        self.assertNotIn(end, ids)
        self.assertEqual(ids[-len(tok('<think>\n\n</think>\n\n', add_special_tokens=False).input_ids):],
                         tok('<think>\n\n</think>\n\n', add_special_tokens=False).input_ids)
        past = cs.assistant_ids(tok, [1000, 2000, end], end)
        self.assertEqual(past, tok('<|im_start|>assistant\n', add_special_tokens=False).input_ids + [1000, 2000]
                         + tok('<|im_end|>\n', add_special_tokens=False).input_ids)
        self.assertNotIn('think', ''.join(map(chr, past)))

    def test_first_turn_is_apart_prompt(self):
        tok, end = FakeTokenizer(), 7
        talk = [dict(wording='w0', code='def f():\n    return 1\n', turn=0)] + [dict(wording=f'w{t}', code='', turn=t) for t in range(1, 4)]
        self.assertEqual(cs.chat_prompt(tok, talk, {}, 0, end), cs.apart_prompt(tok, talk[0]))

    def test_later_turns_hold_earlier_answers(self):
        tok, end = FakeTokenizer(), 7
        talk = [dict(wording='w0', code='x = 1\n', turn=0), dict(wording='w1', code='', turn=1)]
        prompt = cs.chat_prompt(tok, talk, {0: [65, 66, end]}, 1, end)
        text = ''.join(map(chr, prompt))
        self.assertIn('w0\n\n```python\nx = 1\n\n```', text)
        self.assertIn('AB<|im_end|>\n', text)
        self.assertTrue(text.endswith('w1<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'))


def synthetic(seed, n=20, words=40):
    rng = np.random.default_rng(seed)
    prompt = [int(x) for x in rng.integers(0, words, 4)]
    output = [int(x) for x in rng.integers(0, words, n)]
    looks = (rng.integers(0, words, n), rng.integers(0, words, n), rng.random(n) * 2, rng.integers(0, words, n))
    text = adapt.Text('dev', prompt, output, slice(0, n))
    return text, tuple(np.asarray(x) for x in looks), list(range(words))


class ScoreTests(unittest.TestCase):
    def test_today_equals_adapt_walk(self):
        text, looks, words = synthetic(3)
        direct = adapt.walk([text], looks, words, None)[0]
        plain = cs.walk_request(adapt, text, looks, words, lambda prompt: CopiedGuess(prompt))
        self.assertEqual(plain, direct)
        self.assertIs(adapt.CopiedGuess, CopiedGuess)

    def test_memory_learns_last_token(self):
        text, looks, words = synthetic(5)
        memory = {}
        cs.walk_request(adapt, text, looks, words, lambda prompt: CopiedGuess(prompt, memory=memory, longest=8))
        out = text.output
        self.assertEqual(memory[tuple(out[-3:-1])], out[-1])
        self.assertIs(adapt.CopiedGuess, CopiedGuess)

    def test_memory_learns_whole_answer(self):
        text, looks, words = synthetic(7, n=12)
        memory = {}
        cs.walk_request(adapt, text, looks, words, lambda prompt: CopiedGuess(prompt, memory=memory, longest=8))
        out, expected = text.output, {}
        for k in range(len(out) - 2):
            expected[tuple(out[k:k + 2])] = out[k + 2]
        for key, value in expected.items():
            self.assertEqual(memory[key], value)

    def test_arm_maker_and_walk_restore_class_on_error(self):
        text, looks, words = synthetic(9)

        def broken(prompt):
            raise RuntimeError('boom')
        with self.assertRaises(RuntimeError):
            cs.walk_request(adapt, text, looks, words, broken)
        self.assertIs(adapt.CopiedGuess, CopiedGuess)


if __name__ == '__main__':
    unittest.main()

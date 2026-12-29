"""Choosing chats written by people: at random, by length alone, no tree twice."""
import unittest

from tools.f2.public_chats import CHATS, LONGEST, TURNS, choose, paths


def message(name, role, user, replies=(), text='hello'):
    return dict(message_id=name, role=role, user_id=user, lang='en', text=text, deleted=False, replies=list(replies))


def tree(number, user, deep=True, text='hello'):
    last = message(f'{number}-e', 'prompter', 'z')
    middle = message(f'{number}-c', 'prompter', 'y', [message(f'{number}-d', 'assistant', 'b', [last] if deep else [])])
    return dict(message_tree_id=f'{number:03}', prompt=message(f'{number}-a', 'prompter', user, [message(f'{number}-b', 'assistant', 'b', [middle])], text))


def words(texts):
    return sum(len(t.split()) for t in texts)


class PublicChats(unittest.TestCase):
    def setUp(self):
        self.trees = [tree(i, f'u{i % 5}') for i in range(60)]

    def test_shape_and_no_tree_twice(self):
        threads, people = choose(self.trees, words, threads=10, people=3)
        self.assertEqual([len(t['chats']) for t in threads], [1] * 10)
        self.assertTrue(all(len(t['chats'][0]['turns']) == TURNS for t in threads))
        self.assertTrue(all(len(p['chats']) == CHATS and all(len(c['turns']) == 1 for c in p['chats']) for p in people))
        first = [c['ids'][0] for row in threads + people for c in row['chats']]
        self.assertEqual(len(first), len(set(first)))

    def test_only_messages_of_people(self):
        threads, _ = choose(self.trees, words, threads=5, people=1)
        self.assertTrue(all(name[-1] in 'ace' for t in threads for name in t['chats'][0]['ids']))

    def test_four_chats_are_by_one_person(self):
        owner = {t['prompt']['message_id']: t['prompt']['user_id'] for t in self.trees}
        _, people = choose(self.trees, words, threads=5, people=3)
        self.assertTrue(all(len({owner[c['ids'][0]] for c in p['chats']}) == 1 for p in people))

    def test_same_seed_same_choice_in_any_order(self):
        self.assertEqual(choose(self.trees, words, 5, 2), choose(self.trees[::-1], words, 5, 2))
        self.assertNotEqual(choose(self.trees, words, 5, 2), choose(self.trees, words, 5, 2, seed=1))

    def test_too_long_and_too_short_are_left_out(self):
        long = [tree(100 + i, 'long', text='a ' * (LONGEST + 1)) for i in range(20)]
        short = [tree(200 + i, f's{i}', deep=False) for i in range(20)]
        threads, people = choose(self.trees + long + short, words, threads=20, people=5)
        names = {c['ids'][0].split('-')[0] for row in threads + people for c in row['chats']}
        self.assertTrue(all(int(n) < 100 for n in names))
        with self.assertRaises(ValueError):
            choose(short, words, threads=1, people=0)

    def test_every_path(self):
        root = message('a', 'prompter', 'u', [message('b', 'assistant', 'v'), message('c', 'assistant', 'v', [message('d', 'prompter', 'u')])])
        self.assertEqual([[m['message_id'] for m in p] for p in paths(root)], [['a', 'b'], ['a', 'c', 'd']])


if __name__ == '__main__':
    unittest.main()

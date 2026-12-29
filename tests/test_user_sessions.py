"""Simulated users (optimizer/serving/user_sessions.py, user_wordings.py): requests, splits, wordings, slots and prompts. No checkpoint.

Synthetic functions and passages keep the tests fast; the real output is checked too when USER_SESSIONS_OUT names it.
"""
import ast
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

from optimizer.serving import coding_sessions as cs
from optimizer.serving import user_sessions as us
from optimizer.serving import user_wordings as uw
from optimizer.serving import user_wordings_new as uwn
from optimizer.serving.workloads import user

REAL = Path(os.environ['USER_SESSIONS_OUT']) if os.environ.get('USER_SESSIONS_OUT') else None
PROSE = ('the method is small and the result holds for most cases while the authors admit a few limits and a sample of '
         'forty people was used to test the claim in one setting').split()


def fake_code(i, j):
    return (f'def f_{i}_{j}(values, scale=1):\n'
            f'    """Sum the values of package {i} function {j} after scaling them."""\n'
            f'    total = 0\n'
            f'    for value in values:\n'
            f'        if value is None:\n'
            f'            continue\n'
            f'        total += value * scale\n'
            f'    if total > 1000:\n'
            f'        return total // 2\n'
            f'    return total\n')


def fake_pools(seed=2):
    table = {f'site:pkg{i}': [(f'site-packages/pkg{i}/m.py', f'f_{i}_{j}', fake_code(i, j)) for j in range(10)] for i in range(80)}
    passages = {f'site:pkg{g}/doc.py': [f'Note {g}.{k} says ' + ' '.join(PROSE[(g + k + n) % len(PROSE)] for n in range(70)) + '.'
                                        for k in range(8)] for g in range(80)}
    return us.make_pools(seed, table, passages, {'site:pkg0', 'site:pkg1'})


def norm(text):
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s{}]', '', text.lower())).strip()


def lines(pools, part):
    """pool name -> the hand-written lines of one part, as strings."""
    out = {}
    for name, items in pools['words'][part].items():
        if name in ('PROJECTS', 'PEOPLE', 'PLACES', 'MONTHS', 'BUDGETS', 'DAYS', 'PLANS'):
            continue
        if name == 'VOICES':
            out[name] = [s for v in items for s in v[2] + v[3]]
        elif name == 'STYLES':
            out[name] = [s[0] for s in items]
        elif name.startswith('REACT'):
            out[name] = [w for pair in items for w in pair]
        else:
            out[name] = list(items)
    out['PLAN_LINES'] = [s for p in pools['words'][part]['PLANS'] for key in ('open', 'worry', 'change') for s in uw.PLANS[p][key]]
    return out


def by_user(items):
    out = defaultdict(list)
    for item in items:
        out[item['user']].append(item)
    return out


class CharTokenizer:
    """Character codes as token ids: enough to see how the prompt pieces nest."""

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(map(chr, ids))


class Rules(unittest.TestCase):
    def test_functions(self):
        source = fake_code(0, 0) + '\ndef tiny(x):\n    return x\n\nclass K:\n' + ''.join(
            '    ' + line + '\n' for line in fake_code(9, 9).splitlines()) + fake_code(1, 1).replace('def f_1_1', 'def test_f')
        self.assertEqual([name for name, _ in us.functions(source)], ['f_0_0', 'K.f_9_9'])
        self.assertEqual(us.functions(fake_code(0, 0).replace('Sum', 'Author: a@b.org Sum')), [])

    def test_prose(self):
        good = ' '.join(PROSE * 3) + '.'
        self.assertTrue(us.clean_prose(good[:700] + '.'))
        for bad in ('```', ' see /Users/someone/file.py', ' mail me@example.org', ' no end', ' Copyright 2020.'):
            self.assertFalse(us.clean_prose(good[:700] + bad), bad)
        self.assertFalse(us.clean_prose(('el metodo es pequeño y la muestra de la gente ' * 20) + '.'))
        text = f'# Title\n\n{good}\n\n| a | b |\n\n```python\nx = 1\n```\n\n{good.replace("method", "idea")}\n\n- bullet\n'
        for chunk in us.doc_chunks(text):
            self.assertTrue(400 <= len(chunk) <= 1800)
            self.assertNotIn('x = 1', chunk)
            self.assertNotIn('|', chunk)

    def test_merge_groups(self):
        texts = [f'{i} ' + 'x' * 200 for i in range(4)]
        out = us.merge_groups({'a': texts, 'b': texts}, {'c': texts[:2]})
        self.assertEqual({r['group'] for r in out}, {'a'})

    def test_slots(self):
        answer = ('The function walks the list once and keeps a running total. It skips empty values without saying so. '
                  'The variable `total_sum` holds it.\n\n1. **Guard the input**: check it first.\n2. **Log skipped values**: '
                  'so they are seen.\n\nThat keeps the behaviour the same for callers today.')
        self.assertEqual(us.name_of(answer), 'total_sum')
        self.assertEqual(us.item_of(answer), 'Log skipped values')
        self.assertIn(us.quote_of(answer), answer)
        self.assertEqual(us.last_line_of(answer), 'That keeps the behaviour the same for callers today.')
        item = dict(text='Why?', template='Why is {name} there?')
        self.assertEqual(us.fill(item, answer), 'Why is total_sum there?')
        for empty in ('', 'Yes.', '```python\nx', None):
            self.assertEqual(us.fill(item, empty), 'Why?')
            for slot in us.SLOTS:
                self.assertEqual(us.fill(dict(text='F', template='a {' + slot + '}'), empty), 'F')
        self.assertEqual(us.fill(dict(text='plain'), answer), 'plain')

    def test_voices_keep_slots(self):
        for way in ('plain', 'lower', 'typos', 'nonnative', 'numbered', 'commas'):
            out = us.voiced(way, 'You said "{last_line}" About the Plan. What would you do?')
            self.assertIn('{last_line}', out)


class Words(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = fake_pools()

    def test_counts(self):
        count = lambda part: len({w for name, v in lines(self.pools, part).items() if name not in ('VOICES', 'STYLES') for w in v})
        self.assertGreaterEqual(count('train'), 300)
        self.assertGreaterEqual(count('test'), 120)
        self.assertGreaterEqual(len(uw.VOICES), 10)
        self.assertGreaterEqual(len(self.pools['words']['train']['TOPICS']), 160)
        self.assertEqual(len(self.pools['words']['test']['TOPICS']), 40)

    def test_parts_do_not_share_or_nearly_share(self):
        train = {norm(w) for v in lines(self.pools, 'train').values() for w in v}
        test = {norm(w) for v in lines(self.pools, 'test').values() for w in v}
        self.assertFalse(train & test)
        sets = [set(w.split()) for w in train]
        for w in test:
            mine = set(w.split())
            for other in sets:
                self.assertLessEqual(len(mine & other) / len(mine | other), 0.7, (w, other))
        for name in ('TOPICS', 'TOPICS_ES', 'PROJECTS', 'PEOPLE', 'PLACES', 'PLANS', 'VOICES', 'STYLES'):
            a, b = self.pools['words']['train'][name], self.pools['words']['test'][name]
            self.assertFalse(set(map(repr, a)) & set(map(repr, b)), name)

    def test_coding_sessions_wordings_unused(self):
        mine = {norm(w) for part in ('train', 'test') for v in lines(self.pools, part).values() for w in v}
        self.assertFalse(mine & {norm(w) for w in cs.FIRST + cs.FOLLOW})


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = fake_pools()
        cls.uses = {}
        built = {}
        for split, n in (('train', 420), ('dev', 24), ('final', 18)):
            cls.uses[split] = us.Uses()
            built[split] = us.build_split(2, split, n, cls.pools, cls.uses[split])
        cls.items = {split: b[0] for split, b in built.items()}
        cls.metas = {split: b[1] for split, b in built.items()}

    def test_deterministic(self):
        again = us.build_all(2, self.pools)
        for split in self.items:
            self.assertEqual(again[split][0], self.items[split])

    def test_shape(self):
        shares = []
        for items in self.items.values():
            for uid, mine in by_user(items).items():
                self.assertEqual([i['place'] for i in mine], list(range(24)), uid)
                talks = defaultdict(list)
                for item in mine:
                    talks[item['talk']].append(item)
                for talk in talks.values():
                    self.assertEqual([i['turn'] for i in talk], list(range(len(talk))))
                    self.assertEqual(len({i['kind'] for i in talk}), 1)
                    self.assertLessEqual(len(talk), 4)
                head, tail = {i['kind'] for i in mine[:20]}, {i['kind'] for i in mine[20:]}
                self.assertEqual(len(tail), 1, uid)
                self.assertFalse(tail & head, uid)
                shares.append(sum(i['kind'] == i['main'] for i in mine[:20]) / 20)
        self.assertTrue(all(0.75 <= s <= 0.85 for s in shares))

    def test_spanish_and_kinds(self):
        final = self.metas['final']
        self.assertEqual(Counter(m['main'] for m in final), {'coder': 6, 'researcher': 6, 'chatter': 6})
        for main in us.MAIN:
            self.assertEqual(sum(m['spanish'] for m in final if m['main'] == main), 2)
        for split in ('train', 'dev'):
            self.assertAlmostEqual(sum(m['spanish'] for m in self.metas[split]) / len(self.metas[split]), 1 / 3, delta=0.09)

    def test_separation(self):
        final, other = self.metas['final'], self.metas['train'] + self.metas['dev']
        for field in ('package', 'group', 'project', 'person', 'place', 'plan', 'voice', 'style'):
            mine = {m[field] for m in final} - {None}
            self.assertFalse(mine & {m[field] for m in other}, field)
        topics = lambda ms: {t for m in ms for t in m['topics'] + m['topics_es']}
        self.assertFalse(topics(final) & topics(other))
        self.assertFalse({m['package'] for m in final} & {'site:pkg0', 'site:pkg1'})

    def test_use_counts(self):
        for split in ('train', 'final'):
            pools = defaultdict(list)
            for (name, word), n in self.uses[split].counts.items():
                if name not in ('package', 'group', 'voice', 'style'):
                    pools[name].append((n, word))
            for name, used in pools.items():
                size = len(self.pools['words']['test' if split == 'final' else 'train'][name])
                mean = sum(n for n, _ in used) / size
                self.assertLessEqual(max(used)[0], max(2.5 * mean, mean + 1.5), (split, name, max(used), mean))

    def test_once_per_user_wordings(self):
        for mine in by_user(self.items['train']).values():
            firsts = [i['text'] for i in mine if i['turn'] == 0]
            self.assertEqual(len(firsts), len(set(firsts)))

    def test_threads_recur_and_code_parses(self):
        again_code = again_note = named = 0
        coders = 0
        for split, items in self.items.items():
            meta = {m['user']: m for m in self.metas[split]}
            for uid, mine in by_user(items).items():
                firsts = [i for i in mine if i['turn'] == 0]
                blocks = [b for i in firsts for b in re.findall(r'```python\n(.*?)\n```', i['text'], re.S)]
                for block in blocks:
                    ast.parse(block)
                notes = [n for i in firsts for n in re.findall(r'Note \d+\.\d+ says', i['text'])]
                again_note += len(notes) > len(set(notes))
                if meta[uid]['main'] == 'coder':
                    coders += 1
                    again_code += len(blocks) > len(set(blocks))
                    word = meta[uid]['project'].lower()
                    named += sum(word in i['text'].lower() for i in firsts) >= 3
        self.assertGreater(again_code, 0.8 * coders)
        self.assertGreater(again_note, 50)
        self.assertGreater(named, 0.95 * coders)

    def test_reacting_follow_ups(self):
        for items in self.items.values():
            follows = [i for i in items if i['turn']]
            self.assertGreaterEqual(sum('template' in i for i in follows) / len(follows), 0.5)
            for item in items:
                self.assertNotRegex(item['text'], r'\{[a-z_]+\}')
                if 'template' in item:
                    self.assertEqual(len(re.findall(r'\{(quote|name|item|last_line)\}', item['template'])), 1)

    def test_no_paths_or_personal_data(self):
        for items in self.items.values():
            for item in items:
                self.assertFalse(us.personal(item['text']), item['text'])

    def test_chat_prompt_nests(self):
        tok = CharTokenizer()
        talk = [dict(text='first question', place=0, user='u'),
                dict(text='second', template='about {name}', place=1, user='u'), dict(text='third', place=2, user='u')]
        outs = {'u|0': list(map(ord, 'Call `do_it` now.')), 'u|1': [67]}
        ids = us.prompt_ids(tok, talk, outs, 2, 0)
        prefix = (cs.user_ids(tok, 'first question') + cs.assistant_ids(tok, outs['u|0'], 0) + cs.user_ids(tok, 'about do_it')
                  + cs.assistant_ids(tok, outs['u|1'], 0))
        self.assertEqual(ids, prefix + list(user(tok, 'third')))
        self.assertEqual(us.prompt_ids(tok, talk, outs, 0, 0), list(user(tok, 'first question')))

    def test_prompt_cap_drops_oldest(self):
        tok = CharTokenizer()
        talk = [dict(text='q' * 1200, place=n, user='u') for n in range(4)]
        ids = us.prompt_ids(tok, talk, {f'u|{n}': [65] * 1000 for n in range(3)}, 3, 0)
        self.assertLessEqual(len(ids), us.MAX_PROMPT)
        self.assertEqual(ids[-len(user(tok, 'q' * 1200)):], list(user(tok, 'q' * 1200)))


class Real(unittest.TestCase):
    """The output of `requests` on this machine, when named."""

    @classmethod
    def setUpClass(cls):
        if REAL is None or not (REAL / 'users.json').exists():
            raise unittest.SkipTest('set USER_SESSIONS_OUT to the requests output')
        cls.metas = json.loads((REAL / 'users.json').read_text())
        cls.items = {split: json.loads((REAL / f'{split}.requests.json').read_text()) for split in ('train', 'dev', 'final')}

    def test_counts_and_separation(self):
        final = [m for m in self.metas if m['split'] == 'final']
        other = [m for m in self.metas if m['split'] != 'final']
        self.assertEqual(Counter(m['main'] for m in final), {'coder': 6, 'researcher': 6, 'chatter': 6})
        self.assertEqual(sum(m['spanish'] for m in final), 6)
        for items in self.items.values():
            self.assertEqual(len(items), 24 * len(by_user(items)))
        for field in ('package', 'project', 'plan', 'voice'):
            self.assertFalse({m[field] for m in final} & {m[field] for m in other}, field)
        self.assertFalse({m['group'].split('/')[0] for m in final} & {m['group'].split('/')[0] for m in other})
        self.assertGreaterEqual(len({r['group'] for r in json.loads((REAL / 'passages.json').read_text())}), 150)

    def test_pasted_material_is_not_shared(self):
        def pasted(items):
            return {p for i in items if i['turn'] == 0 for p in re.findall(r'```python\n(.*?)\n```', i['text'], re.S)}
        self.assertFalse(pasted(self.items['final']) & pasted(self.items['train'] + self.items['dev']))

    def test_coding_sessions_files_unused(self):
        codes = {code for f in cs.choose_files(1) for _, code in f['functions']}
        texts = [i['text'] for items in self.items.values() for i in items]
        for code in codes:
            self.assertFalse(any(code in t for t in texts))

    def test_no_personal_data(self):
        for items in self.items.values():
            for item in items:
                self.assertFalse(us.personal(item['text']), item['text'][:200])


def new_fake_pools():
    table = {f'site:new{i}': [(f'site/new{i}/m.py', f'g_{i}_{j}', fake_code(100 + i, j)) for j in range(10)] for i in range(20)}
    notes = {f'note:g{g}': [f'Fresh {g}.{k} holds ' + ' '.join(PROSE[(g + k + n) % len(PROSE)] for n in range(70)) + '.'
                            for k in range(5)] for g in range(14)}
    return us.new_pools(table, notes)


class NewWords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = fake_pools()
        cls.new = new_fake_pools()['words']['train']
        cls.mine = lines(dict(words=dict(x=dict(cls.new, PLANS=[]))), 'x')
        cls.mine['STYLES'] += [s[2] for s in cls.new['STYLES']]
        cls.mine['PLAN_LINES'] = [s for p in uwn.PLANS.values() for key in ('open', 'worry', 'change') for s in p[key]]

    def test_counts(self):
        self.assertGreaterEqual(len({w for v in self.mine.values() for w in v}), 120)
        self.assertGreaterEqual(len(uwn.VOICES), 6)
        self.assertGreaterEqual(len(uwn.PLANS), 6)
        self.assertGreaterEqual(len(self.new['TOPICS']), 80)

    def test_nothing_shared_or_nearly_shared(self):
        old = [w for part in ('train', 'test') for v in lines(self.old, part).values() for w in v]
        old += [s for p in uw.PLANS.values() for key in ('open', 'worry', 'change') for s in p[key]] + cs.FIRST + cs.FOLLOW
        sets = [(set(norm(w).split()), w) for w in set(old)]
        near = []
        for w in {w for v in self.mine.values() for w in v}:
            a = set(norm(w).split())
            near += [(w, other) for b, other in sets if len(a & b) / len(a | b) > 0.6]
        self.assertEqual(near, [])
        for name in ('TOPICS', 'TOPICS_ES', 'PROJECTS', 'PEOPLE', 'PLACES', 'PLANS', 'MONTHS', 'BUDGETS', 'DAYS'):
            older = {str(w).lower() for part in ('train', 'test') for w in self.old['words'][part][name]}
            self.assertFalse({str(w).lower() for w in self.new[name]} & older, name)
        for name in ('VOICES', 'STYLES'):
            older = {w[0] for part in ('train', 'test') for w in self.old['words'][part][name]}
            self.assertFalse({w[0] for w in self.new[name]} & older, name)


class NewSynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools = new_fake_pools()
        cls.items, cls.metas = us.build_new(3, cls.pools)

    def test_shape(self):
        self.assertEqual(Counter(m['main'] for m in self.metas), {'coder': 6, 'researcher': 6, 'chatter': 6})
        for main in us.MAIN:
            self.assertEqual(sum(m['spanish'] for m in self.metas if m['main'] == main), 2)
        for uid, mine in by_user(self.items).items():
            self.assertEqual([i['place'] for i in mine], list(range(24)), uid)
            head, tail = {i['kind'] for i in mine[:20]}, {i['kind'] for i in mine[20:]}
            self.assertEqual(len(tail), 1)
            self.assertFalse(head & tail)
            self.assertTrue(0.75 <= sum(i['kind'] == i['main'] for i in mine[:20]) / 20 <= 0.85)
            blocks = [b for i in mine for b in re.findall(r'```python\n(.*?)\n```', i['text'], re.S)]
            self.assertLessEqual(max(Counter(blocks).values(), default=0), 3)
            for block in blocks:
                ast.parse(block)

    def test_deterministic(self):
        self.assertEqual(us.build_new(3, self.pools)[0], self.items)

    def test_spanish_requests_have_no_english_instruction(self):
        for item in self.items:
            if item['kind'] == 'spanish':
                for style in uwn.STYLES:
                    self.assertNotIn(style[0], item['text'])

    def test_slots_on_made_up_answers(self):
        answer = ('It is mostly about patience and a little luck in the end. Call `row_total` after that.\n\n'
                  '1. **Start very small**: one go.\n2. **Keep a diary**: daily.\n\nThat should be enough for a first week.')
        filled = 0
        for item in self.items:
            if 'template' in item:
                self.assertTrue(item['noecho'])
                for given in (answer, '', None):
                    text = us.fill(item, given, 'something unrelated')
                    self.assertNotRegex(text, r'\{[a-z_]+\}')
                    filled += text != item['text']
        self.assertGreater(filled, 50)
        echo = dict(text='F', template='why {quote}', noecho=True)
        said = 'Patience matters more than raw talent.'
        self.assertEqual(us.fill(echo, said, 'x ' + said), 'F')
        self.assertNotEqual(us.fill(echo, said, 'x'), 'F')
        call = dict(text='F', template='where is {name}', noecho=True)
        self.assertEqual(us.fill(call, 'Use `row_total` here.', 'def row_total(x):'), 'F')
        self.assertEqual(us.fill(call, 'Use `row_total` here.', 'no code'), 'where is row_total')
        self.assertEqual(us.fill(dict(text='F', template='why {quote}'), said, said), us.fill(dict(text='F', template='why {quote}'), said))


class NewReal(unittest.TestCase):
    """The output of `new` next to that of `requests`, when USER_SESSIONS_OUT names it."""

    @classmethod
    def setUpClass(cls):
        if REAL is None or not (REAL / 'new-users.json').exists():
            raise unittest.SkipTest('set USER_SESSIONS_OUT to the output of requests and new')
        load = lambda name: json.loads((REAL / name).read_text())
        cls.metas, cls.items = load('new-users.json'), load('new.requests.json')
        cls.old_metas = load('users.json')
        cls.old_items = [i for split in ('train', 'dev', 'final') for i in load(f'{split}.requests.json')]
        cls.notes, cls.old_notes = load('new.passages.json'), load('passages.json')

    def test_counts(self):
        self.assertEqual(len(self.metas), 18)
        self.assertEqual(len(self.items), 432)
        self.assertEqual(sum(m['spanish'] for m in self.metas), 6)
        sizes = Counter(r['group'] for r in self.notes)
        self.assertGreaterEqual(len(sizes), 12)
        self.assertGreaterEqual(min(sizes.values()), 4)
        self.assertLessEqual(2 * sum(g.startswith('note:') for g in sizes), len(sizes))

    def test_separation(self):
        for field in ('project', 'person', 'place', 'plan', 'voice', 'style'):
            self.assertFalse({m[field] for m in self.metas} - {None} & {m[field] for m in self.old_metas}, field)
        topics = lambda ms: {t for m in ms for t in m['topics'] + m['topics_es']}
        self.assertFalse(topics(self.metas) & topics(self.old_metas))
        top = lambda key: key.split('/')[0].split(':')[-1].lower()
        older = {top(m[f]) for m in self.old_metas for f in ('package', 'group')} | {top(k) for k in us.excluded_packages()}
        self.assertFalse({top(m['package']) for m in self.metas} & older)
        self.assertFalse({r['group'] for r in self.notes} & {r['group'] for r in self.old_notes})

    def test_passages_and_code_are_new(self):
        old_text = '\n'.join(i['text'] for i in self.old_items)
        flat = ' '.join(old_text.split())
        for row in self.notes:
            self.assertTrue(us.clean_prose(row['text']), row['text'][:80])
            self.assertNotIn(row['text'][:100], {r['text'][:100] for r in self.old_notes})
            self.assertNotIn(' '.join(row['text'][:150].split()), flat)
        codes = us.pasted_code(self.items)
        sessions = {code for f in cs.choose_files(1) for _, code in f['functions']}
        for code in codes:
            ast.parse(code)
            self.assertNotIn(code, old_text)
            self.assertNotIn(code, sessions)

    def test_no_personal_data(self):
        for item in self.items:
            self.assertFalse(us.personal(item['text']), item['text'][:200])


if __name__ == '__main__':
    unittest.main()

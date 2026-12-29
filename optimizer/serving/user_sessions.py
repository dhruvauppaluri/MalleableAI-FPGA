"""Simulated users for the user-memory test (docs/v2/workload-guessers/MANIFEST.md, 2026-12-28). Fixed, not tuned.

  python -m optimizer.serving.user_sessions passages TEXTS.json... [--library] [--docs DIR...] --tokenizer DIR --out PASSAGES.json
  python -m optimizer.serving.user_sessions requests OUT_DIR --passages PASSAGES.json [--train 420] [--dev 24] [--seed 2]
  python -m optimizer.serving.user_sessions new-passages --old OUT_DIR/passages.json --out NEW_PASSAGES.json
  python -m optimizer.serving.user_sessions new OUT_DIR --passages NEW_PASSAGES.json [--seed 3]
  python -m optimizer.serving.user_sessions answers CHECKPOINT OUT_DIR PART [--answer 256] [--batch 64] [--only N] [--seconds 0]

passages: English notes for the researchers: prose answers on a topic, and (--library) docstrings and package descriptions.
requests: OUT_DIR/{train,dev,final}.requests.json (one item per request) and users.json (who each user is). Every user has a
kind, a voice, sometimes a standing instruction, and a thread (a project, a piece of writing, a plan) through their talks.
new: 18 users with wordings of their own (user_wordings_new.py), packages and notes of their own: OUT_DIR/new.requests.json and
new-users.json, strangers to the train, dev and final users found in OUT_DIR.
A follow-up may hold a template with one slot, filled from the previous answer when that exists.
answers: greedy answers, turn by turn over all talks of PART; OUT_DIR/PART.json, rows for states.py.
"""
import argparse
import ast
from collections import Counter, defaultdict
from pathlib import Path
import json
import random
import re
import sys
import sysconfig
import textwrap
import time

from optimizer.serving import coding_sessions as cs
from optimizer.serving import user_wordings as uw
from optimizer.serving import user_wordings_new as uwn
from optimizer.serving.workloads import free_cache, generate, save

MAIN = ('coder', 'researcher', 'chatter')
KIND_WORDS = dict(coder='code', researcher='research', chatter='chat', spanish='spanish')
PER_USER, FIRST_PART, TALK_TURNS = 24, 20, 4
FINAL_USERS, MIN_FUNCTIONS, MIN_PASSAGES, MAX_PROMPT = 18, 8, 4, 3000
TEST_SHARE, REACT_SHARE = 0.3, 0.6
STD_SKIP = {'idlelib', 'lib2to3', 'turtledemo'}
PLAN_ARC = ('start', 'details', 'worry', 'change', 'worry', 'wrap')
ENGLISH = {'the', 'and', 'of', 'to', 'is', 'in', 'that', 'it', 'for', 'with', 'this', 'are', 'as', 'be', 'on', 'by', 'was', 'not', 'or', 'which'}
PATHS = ('/Users/', '/home/', '/private/', '~/', 'C:\\Users', Path.home().name)
PERSONAL = re.compile(r'[\w.+-]+@[\w-]+\.\w+|(?i:copyright|\bauthors?\s*[:=]|__author__|written by [A-Z]|maintainer\s*[:=]|\(c\) \d)')
PROSE_BAD = ('```', '{', '}', '<', '>', '[', ']', '|', '\\', '#', '`', '>>>', '::', 'http', '____', '====', '----')
PAIR_PATTERN = re.compile(r'\b(passages? [AB]\b|[AB] and [AB]\b|[AB] or [AB]\b|of A\b|does B\b|A says|[Bb]oth passages|two passages)')
TYPOS = {'the': 'teh', 'you': 'u', 'your': 'ur', 'please': 'pls', 'because': 'bc', 'with': 'w/', 'about': 'abt', 'what': 'wat',
         'really': 'rly', 'should': 'shud', 'would': 'wud', 'thanks': 'thx', 'something': 'smth', 'without': 'w/o', 'first': 'frist'}


def personal(text):
    return bool(PERSONAL.search(text)) or any(s in text for s in PATHS)


def functions(source):
    """(name, code) of the functions and methods of a file that pass the rules here: 5 to 45 lines, 200 to 2200 ASCII characters."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    lines = source.splitlines()
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nodes.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            nodes += [(f'{node.name}.{sub.name}', sub) for sub in node.body if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))]
    found = []
    for name, node in nodes:
        if node.name.startswith(('test', '__')) and node.name != '__init__':
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        if not 5 <= node.end_lineno - start + 1 <= 45:
            continue
        code = textwrap.dedent('\n'.join(lines[start - 1:node.end_lineno]))
        if not 200 <= len(code) <= 2200 or not code.isascii() or personal(code):
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        found.append((node.lineno, name, code))
    return [(name, code) for _, name, code in sorted(found)]


def excluded_files():
    """Every file of the 12 coding_sessions files (seed 1): left out of all parts."""
    return {f['file'] for f in cs.choose_files(1)}


def excluded_packages():
    """Packages of those files: never a final user's."""
    return {'site:' + f['file'].split('/', 1)[1].split('/')[0].removesuffix('.py').lower()
            for f in cs.choose_files(1) if f['source'] == 'packages'}


def library_files(site=None, stdlib=None):
    """(key, file, path) of the Python files used: site-packages by top-level package, the standard library by top-level
    directory or module. Tests are left out."""
    site = Path(sysconfig.get_path('purelib')) if site is None else Path(site)
    stdlib = Path(sysconfig.get_path('stdlib')) if stdlib is None else Path(stdlib)
    for root, label in ((site, 'site'), (stdlib, 'std')):
        for rel, top in sorted(cs.site_candidates(root)):
            if label == 'std' and (top in STD_SKIP or rel.startswith('site-packages/')):
                continue
            file = f'{"site-packages" if label == "site" else "stdlib"}/{rel}'
            yield f'{label}:{top.lower()}', file, root / rel


def read(path):
    try:
        return path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return ''


def package_table(site=None, stdlib=None, excluded=frozenset()):
    """Package key -> [(file, name, code)]. A function that occurs in two packages (vendored copies) is dropped from both."""
    table, homes = defaultdict(list), defaultdict(set)
    for key, file, path in library_files(site, stdlib):
        if file in excluded:
            continue
        for name, code in functions(read(path)):
            table[key].append((file, name, code))
            homes[code].add(key)
    table = {k: list({c: (f, n, c) for f, n, c in v if len(homes[c]) == 1}.values()) for k, v in sorted(table.items())}
    return {k: v for k, v in table.items() if len(v) >= MIN_FUNCTIONS}


# ---- splits ---------------------------------------------------------------------------------------------------------

def split_pool(seed, tag, items, count=None):
    """dict(train, test): the count items (default 30%) with the lowest sha256 rank are test, order kept."""
    items = list(items)
    count = round(TEST_SHARE * len(items)) if count is None else count
    test = set(sorted(range(len(items)), key=lambda i: cs.rank(seed, f'{tag}:{items[i]!r}'))[:count])
    return dict(train=[w for i, w in enumerate(items) if i not in test], test=[w for i, w in enumerate(items) if i in test])


def bucket_keys(seed, keys, test_share=0.12, dev_share=0.1, final_ok=lambda key: True):
    """Package and group keys by sha256 into final, dev and train. The same key gets the same part as code and as text."""
    out = dict(train=[], dev=[], final=[])
    for key in sorted(keys):
        h = int(cs.rank(seed, f'source:{key.split("/")[0]}')[:12], 16) / 16 ** 12
        part = 'final' if h < test_share else 'dev' if h < test_share + dev_share else 'train'
        out['dev' if part == 'final' and not final_ok(key) else part].append(key)
    return out


def word_lists(lex=uw):
    """name -> list, every pool of hand-written lines that must not be shared between final and other users."""
    out = {name: getattr(lex, name) for name in ('CODE_FIRST', 'CODE_FOLLOW', 'RESEARCH_FIRST', 'RESEARCH_FOLLOW', 'CHAT_FIRST',
                                                'CHAT_FOLLOW', 'SPANISH_FIRST', 'SPANISH_FOLLOW', 'CODE_AND', 'CODE_GOALS',
                                                'CODE_FACTS', 'CODE_OPEN', 'CODE_BACK', 'RESEARCH_DOCS', 'RESEARCH_FACTS',
                                                'RESEARCH_OPEN', 'RESEARCH_BACK', 'PLAN_BACK', 'STYLES', 'VOICES')}
    for name in ('CODE_STAGE', 'RESEARCH_STAGE', 'PLAN_STAGE', 'REACT'):
        out.update({f'{name}:{k}': v for k, v in getattr(lex, name).items()})
    return out


def make_pools(seed, table, passages, cs_packages):
    parts = {name: split_pool(seed, name, items) for name, items in word_lists().items()}
    topics = [t.strip() for t in uw.TOPICS.split(';')]
    topics_es = [t.strip() for t in uw.TOPICS_ES.split(';')]
    parts['TOPICS'] = split_pool(seed, 'TOPICS', topics, 40)
    parts['TOPICS_ES'] = split_pool(seed, 'TOPICS_ES', topics_es, 10)
    parts['PLANS'] = split_pool(seed, 'PLANS', list(uw.PLANS), 4)
    for name in ('PROJECTS', 'PEOPLE', 'PLACES'):
        parts[name] = split_pool(seed, name, getattr(uw, name).split())
    for name in ('MONTHS', 'BUDGETS', 'DAYS'):
        parts[name] = dict(train=getattr(uw, name), test=getattr(uw, name))
    return dict(
        functions=table, passages=passages,
        packages=bucket_keys(seed, table, final_ok=lambda key: key not in cs_packages),
        groups=bucket_keys(seed, passages),
        words={part: {name: split[part] for name, split in parts.items()} for part in ('train', 'test')},
    )


# ---- one user -------------------------------------------------------------------------------------------------------

class Uses:
    """Draws the least used item of a pool (ties at random), so users of a part spread evenly over it."""

    def __init__(self):
        self.counts = Counter()

    def pick(self, rng, name, pool, used=None):
        left = [w for w in pool if used is None or (name, repr(w)) not in used] or list(pool)
        low = min(self.counts[name, repr(w)] for w in left)
        word = rng.choice([w for w in left if self.counts[name, repr(w)] == low])
        self.counts[name, repr(word)] += 1
        if used is not None:
            used.add((name, repr(word)))
        return word


def sizes(rng, total):
    out = []
    while total:
        out.append(min(rng.choice((1, 2, 2, 3, 3, 4)), total))
        total -= out[-1]
    return out


def plan_talks(rng, main, second, last):
    """Talks as (kind, requests): 20 requests of which 15 to 17 of the main kind (which starts), then 4 of kind last."""
    other = rng.randint(3, 5)
    head = [(main, n) for n in sizes(rng, FIRST_PART - other)]
    rest = head[1:] + [(second, n) for n in sizes(rng, other)]
    rng.shuffle(rest)
    return head[:1] + rest + [(last, n) for n in rng.choice(([4], [1, 3], [3, 1], [2, 2]))]


def voiced(way, text):
    """The voice applied to a hand-written line; {slots} are left as they are."""
    if way == 'numbered':
        parts = re.split(r'(?<=[.?!])\s+', text)
        return text if len(parts) < 2 else '\n'.join(f'{i + 1}) {p}' for i, p in enumerate(parts))
    if way == 'commas':
        text = re.sub(r'\.\s+(\w)', lambda m: ', ' + m[1].lower(), text)
        way = 'lower'
    pieces = re.split(r'(\{\w+\})', text)
    for i in range(0, len(pieces), 2):
        p = pieces[i]
        if way == 'lower':
            p = p.lower()
        elif way == 'typos':
            the = iter(range(len(p)))  # 'the' is mistyped every other time; the rest always
            p = re.sub(r"[A-Za-z']+", lambda m: m[0] if m[0].lower() == 'the' and next(the) % 2 else TYPOS.get(m[0].lower(), m[0]), p).lower()
        elif way == 'nonnative':
            p = re.sub(r'\b(a|an|the) (?=[a-z])', '', p)
        pieces[i] = p
    out = ''.join(pieces)
    return out.rstrip('.') if way in ('lower', 'typos') else out


def cluster(rng, items):
    """The functions of a package in the order a person meets them: a first one, those of its file or that call or are
    called by it, then the rest."""
    files = Counter(f for f, _, _ in items)
    start = rng.choice([x for x in items if files[x[0]] >= min(4, max(files.values()))])
    short = start[1].split('.')[-1]

    def far(x):
        calls = re.search(rf'\b{re.escape(x[1].split(".")[-1])}\(', start[2]) or re.search(rf'\b{re.escape(short)}\(', x[2])
        return (x != start, x[0] != start[0], not calls, rng.random())

    return sorted(items, key=far)


def fence(code):
    return f'```python\n{code}\n```'


def library_name(key):
    return f'the {key.split(":", 1)[1].lstrip("_")} library'


class User:
    lex = uw                                                           # the module of the stage and plan lines

    def __init__(self, seed, split, index, main, spanish, pools, uses):
        self.uid = f'{split}-{index:03d}'
        rng = self.rng = random.Random(f'{seed}:{split}:{self.uid}')
        self.words = pools['words']['test' if split == 'final' else 'train']
        self.uses, self.used, self.main = uses, set(), main
        others = [k for k in MAIN if k != main]
        second = rng.choice(others)
        unused = next(k for k in others if k != second)
        self.last = 'spanish' if spanish else unused
        self.voice = uses.pick(rng, 'voice', self.words['VOICES'])
        styles = [s for s in self.words['STYLES'] if main in s[1]]
        self.style = uses.pick(rng, 'style', styles) if rng.random() < 0.5 else None
        self.package = uses.pick(rng, 'package', pools['packages'][split])
        self.group = uses.pick(rng, 'group', pools['groups'][split])
        self.order = cluster(rng, pools['functions'][self.package])
        self.notes = rng.sample(pools['passages'][self.group], len(pools['passages'][self.group]))
        self.topics = rng.sample(self.words['TOPICS'], 4)
        self.topics_es = rng.sample(self.words['TOPICS_ES'], 2)
        self.facts = dict(project=self.one('PROJECTS'), package=library_name(self.package), goal=self.one('CODE_GOALS'),
                          doc=self.one('RESEARCH_DOCS'), person=self.one('PEOPLE'), day=self.one('DAYS'), place=self.one('PLACES'),
                          month=rng.choice(self.words['MONTHS']), budget=rng.choice(self.words['BUDGETS']))
        self.code_facts = rng.sample(self.words['CODE_FACTS'], 2)
        self.research_facts = rng.sample(self.words['RESEARCH_FACTS'], 2)
        self.plan = self.one('PLANS')
        self.said = set()
        self.seen_code, self.seen_text = [], []
        self.meta = dict(user=self.uid, split=split, main=main, second=second, unused=unused, last=self.last, spanish=spanish,
                         voice=self.voice[0], style=self.style and self.style[0], package=self.package, group=self.group)

    def one(self, name, used=None):
        return self.uses.pick(self.rng, name, self.words[name], used)

    def line(self, name):
        return self.one(name, self.used).format(**self.facts)

    # -- the pasted material

    def code(self, revisit, allow_reuse=True):
        rng = self.rng
        again = self.seen_code and (revisit or (allow_reuse and rng.random() < 0.25))
        fn = rng.choice(self.seen_code) if again else next((f for f in self.order if f not in self.seen_code), self.order[0])
        if fn not in self.seen_code:
            self.seen_code.append(fn)
        blocks = fence(fn[2])
        if again and rng.random() < 0.4:
            other = next((f for f in self.order if f != fn and f not in self.seen_code), None)
            if other and len(fn[2]) + len(other[2]) < 3200:
                self.seen_code.append(other)
                blocks += f'\n\n{self.line("CODE_AND")}\n\n{fence(other[2])}'
        return blocks

    def passage(self, taken):
        rng = self.rng
        old = [p for p in self.seen_text if p not in taken]
        if old and rng.random() < 0.25:
            text = rng.choice(old)
        else:
            text = next((p for p in self.notes if p not in self.seen_text and p not in taken), None) or rng.choice(
                [p for p in self.notes if p not in taken])
        if text not in self.seen_text:
            self.seen_text.append(text)
        return text

    def passages(self, pair):
        first = self.passage([])
        return first if not pair else f'Passage A:\n{first}\n\nPassage B:\n{self.passage([first])}'

    # -- the first message of a talk: (spoken part, pasted part)

    def statement(self, key):
        lines = self.lex.PLANS[self.plan][key]
        left = [s for s in lines if s not in self.said] or lines
        s = self.rng.choice(left)
        self.said.add(s)
        s = s.format(**self.facts)
        return s[0].upper() + s[1:]

    def thread_first(self, k, n):
        """The k-th of n talks of the main kind."""
        rng = self.rng
        if self.main == 'coder':
            stages = list(self.lex.CODE_STAGE)
            stage = stages[k * len(stages) // n]
            if k == 0:
                lead = self.line('CODE_OPEN')
            else:
                lead = self.line('CODE_BACK') + (' ' + rng.choice(self.code_facts) if rng.random() < 0.35 else '')
            stage = 'document' if stage == 'revisit' and not self.seen_code else stage
            return f'{lead} {self.line("CODE_STAGE:" + stage)}', self.code(stage == 'revisit', stage != 'understand')
        if self.main == 'researcher':
            stages = list(self.lex.RESEARCH_STAGE)
            stage = stages[k * len(stages) // n]
            if k == 0:
                lead = self.line('RESEARCH_OPEN') + ' ' + self.research_facts[0]
            else:
                lead = self.line('RESEARCH_BACK') + (' ' + rng.choice(self.research_facts) if rng.random() < 0.3 else '')
            lead = lead[0].upper() + lead[1:]
            return f'{lead} {self.line("RESEARCH_STAGE:" + stage)}', self.passages(stage == 'compare')
        arc = PLAN_ARC if n >= len(PLAN_ARC) else ('start',) + PLAN_ARC[1:-1][:max(n - 2, 0)] + ('wrap',)
        stage = arc[k * len(arc) // n]
        plan = self.lex.PLANS[self.plan]
        if k == 0:
            lead = self.statement('open')
        else:
            lead = self.one('PLAN_BACK', self.used).format(ref=plan['ref'].format(**self.facts))
            if stage in ('worry', 'change'):
                lead += ' ' + self.statement(stage)
        return f'{lead} {self.line("PLAN_STAGE:" + stage)}', ''

    def other_first(self, kind):
        """A talk outside the thread."""
        if kind == 'coder':
            return self.line('CODE_FIRST'), self.code(False)
        if kind == 'researcher':
            pair = len(self.notes) > 1 and self.rng.random() < 0.4
            pool = [w for w in self.words['RESEARCH_FIRST'] if bool(PAIR_PATTERN.search(w)) == pair]
            pool = pool or [w for w in self.words['RESEARCH_FIRST'] if not PAIR_PATTERN.search(w)]
            wording = self.uses.pick(self.rng, 'RESEARCH_FIRST', pool, self.used)
            return wording, self.passages(bool(PAIR_PATTERN.search(wording)))
        if kind == 'chatter':
            return self.one('CHAT_FIRST', self.used).format(topic=self.rng.choice(self.topics)), ''
        return self.one('SPANISH_FIRST', self.used).format(topic_es=self.rng.choice(self.topics_es)), ''

    # -- composing

    def first(self, kind, spoken, pasted):
        _, way, openers, closers = self.voice
        if kind == 'spanish':
            way = 'lower' if way in ('lower', 'typos', 'commas') else 'plain'
        spoken = voiced(way, spoken)
        if kind != 'spanish':
            sep = '\n' if way == 'numbered' else ' '
            if self.rng.random() < 0.45:
                spoken = self.rng.choice(openers) + sep + spoken
            if self.rng.random() < 0.3:
                spoken += sep + self.rng.choice(closers)
        text = spoken + ('\n\n' + pasted if pasted else '')
        if self.style and ('chatter' if kind == 'spanish' else kind) in self.style[1]:
            text += '\n\n' + self.style[0]
        return text

    def follow(self, kind):
        """(text, template or None) of a later turn."""
        way = self.voice[1]
        if kind == 'spanish':
            way = 'lower' if way in ('lower', 'typos', 'commas') else 'plain'
        elif way == 'numbered':
            way = 'plain'
        word = KIND_WORDS[kind]
        if self.rng.random() < REACT_SHARE:
            template, fallback = self.one('REACT:' + word, self.used)
            return voiced(way, fallback), voiced(way, template)
        return voiced(way, self.one(word.upper() + '_FOLLOW', self.used)), None

    def build(self):
        talks = plan_talks(self.rng, self.main, self.meta['second'], self.last)
        n_main = sum(kind == self.main for kind, _ in talks)
        items, k, place = [], 0, 0
        for talk_no, (kind, n) in enumerate(talks):
            for turn in range(n):
                item = dict(user=self.uid, main=self.main, kind=kind, talk=talk_no, turn=turn, place=place)
                if turn:
                    item['text'], template = self.follow(kind)
                    if template:
                        item['template'] = template
                elif kind == self.main:
                    item['text'] = self.first(kind, *self.thread_first(k, n_main))
                    k += 1
                else:
                    item['text'] = self.first(kind, *self.other_first(kind))
                items.append(item)
                place += 1
        assert len(items) == PER_USER, len(items)
        self.meta.update(topics=self.topics, topics_es=self.topics_es, project=self.facts['project'], person=self.facts['person'],
                         place=self.facts['place'], plan=self.plan, functions=[f[1] for f in self.seen_code], passages=len(self.seen_text))
        return items, self.meta


def build_split(seed, split, count, pools, uses, user=User):
    """count users, equal shares of the three main kinds; Spanish last for a third of each kind."""
    assert count % 3 == 0
    rng = random.Random(f'{seed}:{split}:order')
    per = count // 3
    mains = [(main, i < round(per / 3)) for main in MAIN for i in range(per)]
    rng.shuffle(mains)
    items, metas = [], []
    for index, (main, spanish) in enumerate(mains):
        mine, meta = user(seed, split, index, main, spanish, pools, uses).build()
        items += mine
        metas.append(meta)
    return items, metas


def build_all(seed, pools, train=420, dev=24, final=FINAL_USERS):
    """Use counts run over one part at a time."""
    return {split: build_split(seed, split, n, pools, Uses()) for split, n in (('train', train), ('dev', dev), ('final', final))}


# ---- the 'new' users: strangers to every other part ------------------------------------------------------------------

NEW_USERS, MAX_PASTES = 18, 3
LEGAL = re.compile(r'(?i)warrant|licen[cs]|trademark|internet (standard|society|official)|this memo|mailing list|e-mail')
REFERENCE = re.compile(r"'\w+'|Notify|Invalid[A-Z]|is returned|BadRequest|\bshall\b|(?i:wizard|environment. variable)")   # not explanation


class NewUser(User):
    """A User with the wordings of user_wordings_new, no function pasted more than 3 times, a standing instruction in the
    language of the request, and slots that are not filled with the user's own words (the noecho key of an item)."""
    lex = uwn

    def __init__(self, *args):
        super().__init__(*args)
        key = self.package.split(':', 1)[1]
        self.facts['package'] = f'the {uwn.NAMES.get(key, key)} library'
        self.pasted = Counter()

    def code(self, revisit, allow_reuse=True):
        rng = self.rng
        seen = [f for f in self.seen_code if self.pasted[f] < MAX_PASTES]
        again = seen and (revisit or (allow_reuse and rng.random() < 0.25))
        fn = rng.choice(seen) if again else (next((f for f in self.order if f not in self.seen_code), None)
                                             or min(self.order, key=lambda f: self.pasted[f]))
        shown = [fn]
        if again and rng.random() < 0.4:
            other = next((f for f in self.order if f != fn and f not in self.seen_code), None)
            if other and len(fn[2]) + len(other[2]) < 3200:
                shown.append(other)
        for f in shown:
            self.pasted[f] += 1
            if f not in self.seen_code:
                self.seen_code.append(f)
        return f'\n\n{self.line("CODE_AND")}\n\n'.join(fence(f[2]) for f in shown) if len(shown) > 1 else fence(fn[2])

    def first(self, kind, spoken, pasted):
        if kind == 'spanish':                                          # "de el mus" is said "del mus"
            spoken = re.sub(r'\b([Dd]e|[Aa]) el\b', lambda m: 'del' if m[1].lower() == 'de' else 'al', spoken)
        text = super().first(kind, spoken, pasted)
        if kind == 'spanish' and self.style and text.endswith(self.style[0]):
            text = text[:-len(self.style[0])] + self.style[2]
        return text

    def build(self):
        items, meta = super().build()
        for item in items:
            if 'template' in item:
                item['noecho'] = True
        meta['handwritten'] = self.group.startswith('note:')
        return items, meta


def pasted_code(items):
    return {code for item in items for code in re.findall(r'```python\n(.*?)\n```', item['text'], re.S)}


def new_table(taken=frozenset(), sources=None):
    """package_table over the other Python installations of user_wordings_new.SOURCES, without the functions in taken."""
    table, homes = defaultdict(list), defaultdict(set)
    for label, root, tops in uwn.SOURCES if sources is None else sources:
        root = Path(root)
        for rel, top in sorted(cs.site_candidates(root)):
            if top not in tops or (label == 'std' and rel.startswith('site-packages/')):
                continue
            for name, code in functions(read(root / rel)):
                key = f'{label}:{top.lower()}'
                homes[code].add(key)
                if code not in taken:
                    table[key].append((f'{label}/{rel}', name, code))
    table = {k: list({c: (f, n, c) for f, n, c in v if len(homes[c]) == 1}.values()) for k, v in sorted(table.items())}
    return {k: v for k, v in table.items() if len(v) >= MIN_FUNCTIONS}


def new_pools(table, notes):
    words = word_lists(uwn)
    words['TOPICS'] = [t.strip() for t in uwn.TOPICS.split(';')]
    words['TOPICS_ES'] = [t.strip() for t in uwn.TOPICS_ES.split(';')]
    words['PLANS'] = list(uwn.PLANS)
    for name in ('PROJECTS', 'PEOPLE', 'PLACES'):
        words[name] = getattr(uwn, name).split()
    for name in ('MONTHS', 'BUDGETS', 'DAYS'):
        words[name] = getattr(uwn, name)
    return dict(functions=table, passages=notes, packages=dict(new=sorted(table)), groups=dict(new=sorted(notes)),
                words=dict(train=words))


def build_new(seed, pools, count=NEW_USERS):
    return build_split(seed, 'new', count, pools, Uses(), NewUser)


def new_passages(args):
    """The hand-written notes and the prose of the documents of user_wordings_new, none opening like an old passage."""
    old = {r['text'][:100] for r in json.loads(args.old.read_text())}
    groups = {g: set(texts) for g, texts in uwn.NOTES.items()}
    for group, pattern in uwn.DOCS.items():
        paths = sorted(Path(uwn.CELLAR).glob(pattern))
        if paths:
            keep = uwn.DOC_KEEP.get(group)
            chunks = [c for c in doc_chunks(read(paths[-1]), 25, 2) if c[:100] not in old and not LEGAL.search(c)
                      and (c.startswith(keep) if keep else not REFERENCE.search(c))]
            groups[group] = set(chunks[:10])
        else:
            print('not found:', group, flush=True)
    out = merge_groups(groups)
    save(args.out, out)
    print(len(out), 'passages', dict(Counter(r['group'] for r in out)), flush=True)


def new(args):
    earlier = set()
    for split in ('train', 'dev', 'final'):
        earlier |= pasted_code(json.loads((args.out_dir / f'{split}.requests.json').read_text()))
    earlier |= {code for f in cs.choose_files(1) for _, code in f['functions']}
    pools = new_pools(new_table(earlier), load_passages(args.passages))
    items, metas = build_new(args.seed, pools)
    save(args.out_dir / 'new.requests.json', items)
    save(args.out_dir / 'new-users.json', metas)
    print('new', len(metas), 'users', len(items), 'requests', sum('template' in i for i in items), 'with a slot',
          len(pools['packages']['new']), 'packages', len(pools['groups']['new']), 'passage groups', flush=True)


# ---- follow-ups that react ------------------------------------------------------------------------------------------

GENERIC = re.compile(r"(?i)\b(explanation|example|summary|overview|step|steps|solution|note|notes|key|here|conclusion|code|output|final|"
                     r"answer|points|tips|breakdown|analysis|function|explicaci|ejemplo|resumen|conclusi|consejos|paso)")
NOT_NAMES = {'self', 'cls', 'none', 'true', 'false', 'python', 'print', 'return', 'the', 'and', 'for', 'def', 'int', 'str', 'list', 'dict',
             'len', 'class', 'import', 'from', 'pytest', 'args', 'kwargs', 'your', 'example', 'result', 'value'}


def prose_of(answer):
    return re.sub(r'```.*?(```|\Z)', '\n', answer, flags=re.S)


def plain(text):
    return re.sub(r'\s+', ' ', re.sub(r'[*`_#]+(?=\W|$)|(?<=\W)[*`#]+|\*\*|`', '', text)).strip(' :-')


def fits(phrase, low, high):
    if re.search(r'(?i)\?|\b(you|your|please|list form)\b|\b(is|are|the|a|an|of|to|and|or|with|for|that)\W*$', phrase):
        return False
    return (low <= len(phrase.split()) <= high and len(phrase) <= 90 and bool(re.match(r'[^\W\d_]', phrase))
            and not GENERIC.search(phrase) and not re.search(r'["{}«»<>=|\\]', phrase) and phrase.count('(') == phrase.count(')'))


def quote_of(answer):
    text = prose_of(answer)
    for bold in re.findall(r'\*\*([^*\n]+)\*\*', text):
        if fits(plain(bold), 2, 8):
            return plain(bold)
    sentences = [s for line in text.split('\n') if not re.match(r'\s*(#|\||[-*•] |\d+[.)] )', line)
                 for s in re.findall(r'[^.!?]+[.!?]', line)]
    for sentence in sentences[1:] + sentences[:1]:
        sentence = plain(sentence[:-1])
        for clause in [sentence] + re.split(r'[,;:]\s+', sentence):
            if fits(clause, 4, 10) and not re.match(r"(?i)(sure|certainly|of course|yes|great|let|feel|here|if|i hope|claro|por supuesto)\b", clause):
                return clause
    return None


def name_of(answer):
    ticks = re.findall(r'`([A-Za-z_]\w{2,30})(?:\(\))?`', prose_of(answer))
    code = re.findall(r'^\s*(?:def\s+([A-Za-z_]\w{2,30})|([A-Za-z_]\w{2,30})\s*=[^=])', answer, flags=re.M)
    for name in [t for t in ticks if '_' in t] + [a or b for a, b in code]:  # identifiers only: no modules, classes or project names
        if (name.lower() not in NOT_NAMES and name not in sys.stdlib_module_names and (name[0].islower() or '_' in name)
                and not name.startswith(('__', 'test'))):
            return name
    return None


def item_of(answer):
    rows = re.findall(r'^\s*(?:#{1,4}\s*)?(?:\d+[.)]|[-*•])\s+(.+)$', prose_of(answer), flags=re.M)
    for row in rows[1:2] + rows[:1] + rows[2:4]:
        head = plain(re.split(r'\*\*\s*[:\-–—]|:\s|:\*\*|\s[-–—]\s|(?<=\w)\.(\s|$)', row)[0] or '').rstrip('.!;,')
        for phrase in (head, plain(re.split(r'[,;(]', head)[0])):
            if fits(phrase, 1, 9) and len(phrase) > 5:
                return phrase
    return None


def last_line_of(answer):
    if answer.count('```') % 2:
        return None
    lines = [l for l in prose_of(answer).split('\n') if l.strip() and not re.match(r'\s*(#|\||[-*•] |\d+[.)] )', l)]
    for line in reversed(lines[-3:]):
        for sentence in reversed(re.findall(r'[^.!?]+[.!?](?=\s|$)', line)):
            sentence = plain(sentence)
            if (4 <= len(sentence.split()) <= 18 and not re.search(r'["{}«»=|]|(?i:let me know|feel free|hope|if you|enjoy|happy|good luck|\?|please|you asked|avísame|espero|si tienes|si necesitas|suerte|disfruta)', sentence)
                    and not GENERIC.search(sentence)):
                return sentence
    return None


SLOTS = dict(quote=quote_of, name=name_of, item=item_of, last_line=last_line_of)


def echoes(slot, value, asked, answer):
    """True when a fill would hand the user's own words back to them, or (a name) is a function and not a value."""
    if slot == 'name':
        return re.search(rf'\b{re.escape(value)}\(', f'{asked}\n{answer}') is not None
    flat = lambda t: ' '.join(re.findall(r'\w+', t.lower()))
    return flat(value) in flat(asked)


def fill(item, answer, asked=''):
    """The text of a request given the previous answer of its talk (a string): the template with its slot filled, or the fallback.
    asked: the earlier requests of the talk, read for items with noecho."""
    template = item.get('template')
    if not template or answer is None:
        return item['text']
    slot = re.search(r'\{(\w+)\}', template)[1]
    value = SLOTS[slot](answer)
    if value is not None and item.get('noecho') and echoes(slot, value, asked, answer):
        value = None
    return item['text'] if value is None else template.replace('{' + slot + '}', value)


# ---- passages -------------------------------------------------------------------------------------------------------

def clean_prose(text):
    """True for ASCII-ish English prose of 400 to 1800 characters that ends cleanly, with no code, markup or personal data."""
    if not 400 <= len(text) <= 1800 or sum(ord(c) > 127 for c in text) > 0.01 * len(text):
        return False
    if any(s in text for s in PROSE_BAD) or personal(text) or text[-1] not in '.!?"\')':
        return False
    words = re.findall(r"[A-Za-z']+", text.lower())
    return len(words) >= 60 and sum(w in ENGLISH for w in words) >= 0.12 * len(words)


NOISE = re.compile(r'(?i)\brelease|\bversion \d|v?\d+\.\d+\.\d+|pip install|\binstall|contribut|documentation|changelog|sponsor|licen[cs]e|deprecat')
SECTION = re.compile(r'(Parameters|Returns|Raises|Yields|See [Aa]lso|Attributes|Examples?|Args|Arguments|Usage|Options)\b| : ')


def tidy(paragraph):
    paragraph = re.sub(r':\w+(?::\w+)?:~?', '', paragraph)
    paragraph = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', paragraph)
    return re.sub(r'\s+', ' ', paragraph.replace('``', '').replace('`', '').replace('**', '')).strip()


def chunked(paragraphs):
    """Consecutive good paragraphs joined into chunks of 400 to 1800 characters."""
    out, buf = [], ''
    for p in list(dict.fromkeys(paragraphs)) + [None]:
        if p is None or (buf and len(buf) + 2 + len(p) > 1800) or len(buf) > 900:
            if clean_prose(buf):
                out.append(buf)
            buf = ''
        if p is not None and len(p) <= 1800:
            buf = buf + '\n\n' + p if buf else p
    return out


def doc_chunks(text, words=12, sentences=1):
    """Prose chunks of markdown, rst or a docstring: code, tables, lists, headings and indented blocks are dropped."""
    text = re.sub(r'```.*?(```|\Z)', '\n\n', text, flags=re.S)
    paragraphs = []
    for block in re.split(r'\n\s*\n|\n(?=#)', text):
        lines = [l for l in block.split('\n') if l.strip() and not l.startswith('#') and not re.fullmatch(r'\s*[=\-~^*]{3,}\s*', l)]
        if not lines or any(re.match(r'\s*([-*+•|>:]|\.\.|\d+[.)] |>>>)|\s{4}', l) for l in lines):
            continue
        p = tidy(' '.join(l.strip() for l in lines))
        if len(p.split()) >= words and len(re.findall(r'[.!?](\s|$)', p)) >= sentences and not SECTION.search(p) and not NOISE.search(p) and p[-1] in '.!?' and not any(s in p for s in PROSE_BAD) and not personal(p) and not re.match(r'(Sure|Certainly|Of course|Here)\b', p):
            paragraphs.append(p)
    return chunked(paragraphs)


def chatty(text):
    words = re.findall(r"[A-Za-z']+", text.lower())
    return sum(w in ('you', 'your', "you're", 'yours', 'i', "i'm", 'my') for w in words) > 0.05 * len(words)


def answer_passages(paths, tok):
    """topic -> prose of the English answers about it (rows whose source names a topic)."""
    groups = defaultdict(set)
    for path in paths:
        for row in json.loads(Path(path).read_text()):
            source = row.get('source', '').strip()
            if row.get('task') in ('English', 'open question', 'summarise') and not source.startswith('own ') and not source.endswith('.py') and '(' not in source:
                ids = json.loads(row['output']) if isinstance(row['output'], str) else row['output']
                text = re.sub(r'^\s*(\d+[.)]|[-*•])\s+', '\n', tok.decode(ids, skip_special_tokens=True), flags=re.M)
                groups[f'topic:{source.lower()}'].update(c for c in doc_chunks(text, 6) if not chatty(c))
    return groups


def library_passages(site=None, stdlib=None, excluded=frozenset()):
    """Module group -> prose of its docstrings and of the package's description and documents. A group is "key" or
    "key/file" with the key of package_table, so a package's text and code land in the same part."""
    site = Path(sysconfig.get_path('purelib')) if site is None else Path(site)
    stdlib = Path(sysconfig.get_path('stdlib')) if stdlib is None else Path(stdlib)
    groups = defaultdict(set)
    for key, file, path in library_files(site, stdlib):
        if file in excluded:
            continue
        try:
            tree = ast.parse(read(path))
        except (SyntaxError, ValueError):
            continue
        docs = [ast.get_docstring(n) or '' for n in ast.walk(tree)
                if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        groups[f'{key}/{file.split("/", 1)[1]}'].update(doc_chunks('\n\n'.join(docs), 25, 2))
    for meta in sorted(site.glob('*.dist-info')):
        top = read(meta / 'top_level.txt').split()
        name = next((t for t in top if not t.startswith('_')), meta.name.split('-')[0]).lower().split('/')[0]
        groups[f'site:{name}'].update(doc_chunks(read(meta / 'METADATA').partition('\n\n')[2]))
    for path in sorted(site.rglob('*')):
        if path.suffix in ('.md', '.rst') and not any(p.endswith('.dist-info') for p in path.parts) and path.is_file():
            groups[f'site:{path.relative_to(site).parts[0].lower()}'].update(doc_chunks(read(path)))
    return groups


def doc_passages(dirs):
    out = defaultdict(set)
    for root in map(Path, dirs):
        for path in sorted(root.rglob('*')):
            if path.suffix in ('.md', '.rst') and 'workload-guessers' not in path.relative_to(root).parts and path.is_file():
                out[f'{root.name}/{path.relative_to(root).as_posix()}'].update(doc_chunks(read(path)))
    return out


def merge_groups(*sources):
    """(group, text) rows: a text that opens like one already taken is dropped; groups under 4 passages are left out."""
    seen, out = set(), []
    for groups in sources:
        for group in sorted(groups):
            keep = []
            for text in sorted(groups[group]):
                if text[:100] not in seen:
                    seen.add(text[:100])
                    keep.append(text)
            if len(keep) >= MIN_PASSAGES:
                out += [dict(group=group, text=t) for t in keep]
    return out


def passages(args):
    from transformers import AutoTokenizer
    sources = [library_passages(excluded=excluded_files())] if args.library else []
    if args.texts:
        if not args.tokenizer:
            raise SystemExit('--tokenizer is needed to decode the text rows')
        sources.append(answer_passages(args.texts, AutoTokenizer.from_pretrained(args.tokenizer)))
    sources.append(doc_passages(args.docs))
    out = merge_groups(*sources)
    save(args.out, out)
    groups = Counter(r['group'].split(':')[0] for r in {r['group']: r for r in out}.values())
    print(len(out), 'passages in groups', dict(groups), flush=True)


# ---- requests -------------------------------------------------------------------------------------------------------

def load_passages(path):
    groups = defaultdict(list)
    for row in json.loads(Path(path).read_text()):
        groups[row['group']].append(row['text'])
    return dict(groups)


def requests(args):
    notes = load_passages(args.passages)
    table = package_table(excluded=excluded_files())
    pools = make_pools(args.seed, table, notes, excluded_packages())
    built = build_all(args.seed, pools, args.train, args.dev)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metas = []
    for split, (items, users) in built.items():
        save(args.out_dir / f'{split}.requests.json', items)
        metas += users
        print(split, len(users), 'users', len(items), 'requests', sum('template' in i for i in items), 'with a slot',
              sum(i['turn'] > 0 for i in items), 'follow-ups', flush=True)
    save(args.out_dir / 'users.json', metas)
    for name in ('packages', 'groups'):
        print(name, {k: len(v) for k, v in pools[name].items()}, flush=True)


# ---- answers --------------------------------------------------------------------------------------------------------

def item_key(item):
    return f"{item['user']}|{item['place']}"


def texts_of(tok, talk, outs, upto):
    """The final texts of turns 0 to upto of a talk, each filled from the answer before it."""
    texts = []
    for k in range(upto + 1):
        answer = tok.decode(outs[item_key(talk[k - 1])], skip_special_tokens=True) if k else None
        texts.append(fill(talk[k], answer, '\n'.join(texts)))
    return texts


def prompt_ids(tok, talk, outs, turn, end):
    """Chat prompt of one turn: the earlier turns of the talk with their answers; the oldest are dropped past MAX_PROMPT tokens."""
    texts = texts_of(tok, talk, outs, turn)
    history = [(texts[k], outs[item_key(talk[k])]) for k in range(turn)]
    while True:
        ids = cs.chat_ids(tok, history, texts[turn], end)
        if len(ids) <= MAX_PROMPT or not history:
            return ids
        history = history[1:]


ROOM = 48_000                       # places of a batch, prompt and answer; about 5.5 GB of cache in half precision


def generate_turn(holder, todo, outs, args, partial, device, dtype, started):
    """Greedy answers for (key, prompt) pairs, longest last; saved every 20 batches. False when the time limit stops it."""
    if not todo:
        return True
    if 'model' not in holder:
        from transformers import AutoModelForCausalLM
        holder['model'] = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=dtype).to(device).eval()
    todo.sort(key=lambda kp: len(kp[1]))
    batch_no = -1
    while todo:
        batch_no += 1
        count = min(args.batch, len(todo))               # a batch holds at most ROOM places, so long talks fit in memory
        while count > 1 and count * (len(todo[count - 1][1]) + args.answer) > ROOM:
            count -= 1
        part, todo = todo[:count], todo[count:]
        for (key, _), answer in zip(part, generate(holder['model'], holder['tok'], [p for _, p in part], args.answer, device)):
            outs[key] = answer
        if (batch_no + 1) % 20 == 0:
            save(partial, outs)
        if (batch_no + 1) % 10 == 0:
            free_cache(device)
        print(f'{len(outs)} answers, {time.time() - started:.0f} s', flush=True)
        if args.seconds and time.time() - started > args.seconds:
            save(partial, outs)
            return False
    save(partial, outs)
    return True


def answers(args):
    import torch
    from transformers import AutoTokenizer
    out = args.out_dir
    items = json.loads((out / f'{args.part}.requests.json').read_text())
    if args.only:
        users = set(list(dict.fromkeys(i['user'] for i in items))[:args.only])
        items = [i for i in items if i['user'] in users]
    talks = defaultdict(list)
    for item in items:
        talks[(item['user'], item['talk'])].append(item)
    for talk in talks.values():
        talk.sort(key=lambda it: it['turn'])
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dtype = torch.float16 if device in ('cuda', 'mps') else torch.float32
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    end = tok.convert_tokens_to_ids(cs.END)
    partial = out / f'{args.part}.partial.json'
    outs = json.loads(partial.read_text()) if partial.exists() else {}
    holder, started = dict(tok=tok), time.time()
    for turn in range(TALK_TURNS):
        todo = [(item_key(talk[turn]), prompt_ids(tok, talk, outs, turn, end)) for talk in talks.values()
                if len(talk) > turn and item_key(talk[turn]) not in outs]
        if not generate_turn(holder, todo, outs, args, partial, device, dtype, started):
            print('stopped at the time limit; run again to resume', flush=True)
            return
    rows = []
    for talk in talks.values():
        texts = texts_of(tok, talk, outs, len(talk) - 1)
        for turn, item in enumerate(talk):
            rows.append(dict(prompt=prompt_ids(tok, talk, outs, turn, end), output=outs[item_key(item)], part='dev', user=item['user'],
                             main=item['main'], kind=item['kind'], talk=item['talk'], turn=item['turn'], place=item['place'],
                             text=texts[turn]))
    rows.sort(key=lambda r: (r['user'], r['place']))
    save(out / f'{args.part}.json', rows)
    partial.unlink(missing_ok=True)
    print(args.part + '.json:', len(rows), 'rows', round(time.time() - started), 's', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    req = sub.add_parser('requests')
    req.add_argument('out_dir', type=Path)
    req.add_argument('--passages', type=Path, required=True)
    req.add_argument('--train', type=int, default=420)
    req.add_argument('--dev', type=int, default=24)
    req.add_argument('--seed', type=int, default=2)
    fresh = sub.add_parser('new')
    fresh.add_argument('out_dir', type=Path)
    fresh.add_argument('--passages', type=Path, required=True)
    fresh.add_argument('--seed', type=int, default=3)
    notes = sub.add_parser('new-passages')
    notes.add_argument('--old', type=Path, required=True)
    notes.add_argument('--out', type=Path, required=True)
    pas = sub.add_parser('passages')
    pas.add_argument('texts', nargs='*', type=Path)
    pas.add_argument('--library', action='store_true')
    pas.add_argument('--docs', nargs='*', type=Path, default=[])
    pas.add_argument('--tokenizer', type=Path)
    pas.add_argument('--out', type=Path, required=True)
    ans = sub.add_parser('answers')
    ans.add_argument('checkpoint')
    ans.add_argument('out_dir', type=Path)
    ans.add_argument('part', choices=('train', 'dev', 'final', 'new'))
    ans.add_argument('--answer', type=int, default=256)
    ans.add_argument('--batch', type=int, default=64)
    ans.add_argument('--seconds', type=float, default=0)
    ans.add_argument('--only', type=int, default=0, help='first N users only')
    args = parser.parse_args()
    if args.command == 'requests':
        requests(args)
    elif args.command == 'passages':
        passages(args)
    elif args.command == 'new':
        new(args)
    elif args.command == 'new-passages':
        new_passages(args)
    else:
        if not 1 <= args.batch <= 128:
            parser.error('--batch must be 1 to 128')
        answers(args)


if __name__ == '__main__':
    main()

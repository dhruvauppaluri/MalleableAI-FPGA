"""Coding sessions for the kept-copies test of docs/v2/workload-guessers/MANIFEST.md (2026-12-28). Fixed, not tuned.

  python -m optimizer.serving.coding_sessions requests OUT_DIR [--seed 1]
  python -m optimizer.serving.coding_sessions answers CHECKPOINT OUT_DIR [--answer 320] [--batch 8]
  python -m optimizer.serving.coding_sessions score OUT_DIR --checkpoint DIR --first s3.pt --second t3.pt --out RESULT.json [--limit 1000000]

requests: OUT_DIR/sessions.json, 12 sessions on one Python file each (6 of this repository, 6 of the venv's packages), 4 functions
a session, 4 requests a function. Files and functions are drawn by sha256 rank, wordings by a seeded random.Random.
answers: greedy answers in two ways, OUT_DIR/apart.json and OUT_DIR/chat.json; then run states.py on each (see score's note).
score: walks every request with the real classes, by the rules of adapt.walk, and reports each arm against 'today'.
"""
import argparse
import ast
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sysconfig
import textwrap
import time

from optimizer.serving.workloads import free_cache, generate, save, user

REPO = Path(__file__).resolve().parents[2]
REPO_DIRS = ('compiler', 'optimizer', 'tools', 'sim')
SITE_SKIP = {'compiler', 'malleable', 'optimizer', 'verification', '_distutils_hack', 'setuptools', 'torchgen'}
SESSIONS, REPO_FILES, PACKAGE_FILES, FUNCTIONS, TURNS = 12, 6, 6, 4, 4
ARMS = ('today', 'always', 'proven', 'proven emptied')
WAYS = ('apart', 'chat')
MEMORY_LIMIT = 1_000_000
END = '<|im_end|>'

FIRST = [
    'Can you explain what this function does, step by step?',
    'Find the bug in this function and show the fixed version.',
    'Add a docstring to this function.',
    'Add type hints to this function.',
    'Write unit tests for this function with pytest.',
    'Make this easier to read without changing what it does.',
    'What happens if this gets empty input?',
    'Which edge cases does this one not handle?',
    'what is this for, roughly? where would someone call it',
    'Could this be faster? Where is the time going?',
    'Review this for security problems.',
    'Rewrite this so it does not mutate its inputs.',
    'explain it like i am new to python',
    'Would this break on an older Python version? Check it.',
    'Turn this into a small command line script that calls it.',
    'Is anything here written in a hurry? Tell me what you would tidy first.',
]

FOLLOW = [
    'Can you give me the whole function back with debug logging added?',
    'Show this function again with error handling for bad input, full code please.',
    'Rename the variables in it to something clearer and send the full function.',
    'Write a short usage example for it.',
    'What is its time complexity, and why?',
    'Give me a shorter version of this function that behaves the same.',
    'Make it fully type-checked: full function with annotations mypy would accept.',
    'Which line in it is most likely to fail, in your view?',
    'Add a few asserts at the top of it and return the whole thing.',
    'write a test that passes it a None',
    'Return the full function with a guard for empty input.',
    'ok and what does it return for a single element?',
    'Explain only the most involved part of it.',
    'Convert it to a generator and give me the full function.',
    'How would you name it differently if it lived in a library?',
    'tests for the weird cases only pls',
    'Split it into two smaller functions and show all of them.',
    'Make it pure, no side effects. Show the whole thing.',
    'What would you change if it had to run a million times a second?',
    'Add a docstring that lists every exception it can raise, then give me the function.',
    'can you make it print less and log more',
    'What is the simplest input that would make it crash?',
    'Could a dict lookup replace the branching in it? Show the full function.',
    'Put the magic numbers into named constants and show it.',
    'Is there a way to write it without a loop? Show it if so.',
    'Turn it into a function that only returns a value, complete code.',
    'Give me the same function with a timeout parameter added.',
    'Does it still work if the input is a tuple instead of a list?',
    'Make it async, the whole function.',
    'Explain the return value in one sentence.',
    'Write property-based tests for it with hypothesis.',
    'Rewrite it with early returns and show the result.',
    'Is there a standard library function that already does this?',
    'What does it do with duplicates?',
    'Add a keyword argument for the default and send the full thing back.',
    'Can you cut the nesting down? Full function, please.',
]
assert len(FIRST) == 16 and len(FOLLOW) == 36


def rank(seed, text):
    return sha256(f'{seed}:{text}'.encode()).hexdigest()


def eligible_functions(source):
    """(line, qualname, code) of the functions and methods (top level or in a class) that pass the size rules, in file order."""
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
    for qualname, node in nodes:
        if node.name.startswith('test'):
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        if not 8 <= node.end_lineno - start + 1 <= 45:
            continue
        code = textwrap.dedent('\n'.join(lines[start - 1:node.end_lineno]))
        if not 300 <= len(code) <= 2200 or not code.isascii():
            continue
        found.append((node.lineno, qualname, code))
    return sorted(found)


def eligible_file(path):
    try:
        found = eligible_functions(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError):
        return []
    return found if len(found) >= FUNCTIONS else []


def site_candidates(root):
    """(relative path, top-level package) of the venv's Python files that may be used."""
    out = []
    for path in root.rglob('*.py'):
        parts = path.relative_to(root).as_posix().split('/')
        top = parts[0][:-3] if len(parts) == 1 else parts[0]
        if top in SITE_SKIP or parts[-1].startswith('test_'):
            continue
        if any(p in ('tests', 'test', '__pycache__') or p.endswith(('.dist-info', '.egg-info')) for p in parts[:-1]):
            continue
        out.append(('/'.join(parts), top))
    return out


def choose_files(seed, root=REPO, site=None):
    """Six files of this repository and six of the site-packages, each with its eligible functions (by hash rank)."""
    site = Path(sysconfig.get_path('purelib')) if site is None else Path(site)
    listed = subprocess.run(['git', 'ls-files', '--', *REPO_DIRS], cwd=root, capture_output=True, text=True, check=True).stdout.split()
    repo = [p for p in listed if p.endswith('.py') and p != 'optimizer/serving/coding_sessions.py']
    picked = []
    for rel in sorted(repo, key=lambda p: rank(seed, p)):
        if sum(f['source'] == 'repo' for f in picked) == REPO_FILES:
            break
        found = eligible_file(root / rel)
        if found:
            picked.append(dict(file=rel, source='repo', functions=found))
    used = set()
    for rel, top in sorted(site_candidates(site), key=lambda c: rank(seed, f'site-packages/{c[0]}')):
        if sum(f['source'] == 'packages' for f in picked) == PACKAGE_FILES:
            break
        if top in used:
            continue
        found = eligible_file(site / rel)
        if found:
            used.add(top)
            picked.append(dict(file=f'site-packages/{rel}', source='packages', functions=found))
    for f in picked:
        keep = sorted(sorted(f['functions'], key=lambda c: rank(seed, f'{f["file"]}#{c[1]}'))[:FUNCTIONS])
        f['functions'] = [(name, code) for _, name, code in keep]
    return sorted(picked, key=lambda f: rank(seed, f'session:{f["file"]}'))


def build_items(seed, root=REPO, site=None):
    """192 items: one per function and turn of each of the 12 sessions, as dicts (session, source, file, name, function, turn, wording, code)."""
    items = []
    for index, picked in enumerate(choose_files(seed, root, site)):
        rng = random.Random(f'{seed}:{picked["file"]}')
        first, follow = rng.sample(FIRST, FUNCTIONS), rng.sample(FOLLOW, FUNCTIONS * (TURNS - 1))
        for function, (name, code) in enumerate(picked['functions']):
            for turn in range(TURNS):
                wording = first[function] if turn == 0 else follow[function * (TURNS - 1) + turn - 1]
                items.append(dict(session=index, source=picked['source'], file=picked['file'], name=name, function=function,
                                  turn=turn, wording=wording, code=code))
    return items


def pasted(item):
    return item['wording'] + '\n\n```python\n' + item['code'] + '\n```'


def request_text(item, first):
    """The text of a request: the wording and the pasted function on the first request of a talk, the wording only after."""
    return pasted(item) if first else item['wording']


def apart_prompt(tok, item):
    return user(tok, request_text(item, True))


def assistant_ids(tok, answer, end):
    """A past assistant turn: the answer's own token ids, its end token dropped, then the template's end of turn."""
    head = tok('<|im_start|>assistant\n', add_special_tokens=False).input_ids
    tail = tok('<|im_end|>\n', add_special_tokens=False).input_ids
    ids = list(answer)
    if ids and ids[-1] == end:
        ids = ids[:-1]
    return list(head) + ids + list(tail)


def user_ids(tok, text):
    return list(tok(f'<|im_start|>user\n{text}<|im_end|>\n', add_special_tokens=False).input_ids)


def chat_ids(tok, history, text, end):
    """Qwen3 chat prompt: (user text, answer ids) of each earlier turn, then the new user turn with its think block as workloads.user."""
    ids = []
    for user_text, answer in history:
        ids += user_ids(tok, user_text) + assistant_ids(tok, answer, end)
    return ids + list(user(tok, text))


def chat_prompt(tok, talk, outs, turn, end):
    """talk: the items of one function in turn order; outs: the answer ids of its earlier turns, by turn."""
    history = [(request_text(talk[k], k == 0), outs[k]) for k in range(turn)]
    return chat_ids(tok, history, request_text(talk[turn], turn == 0), end)


def requests(args):
    items = build_items(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save(args.out_dir / 'sessions.json', items)
    for index in sorted({i['session'] for i in items}):
        mine = [i for i in items if i['session'] == index]
        print(index, mine[0]['source'], mine[0]['file'], [i['name'] for i in mine if i['turn'] == 0], flush=True)
    print(len(items), 'items written to', args.out_dir / 'sessions.json', flush=True)


def key_of(session, function, turn):
    return f'{session}-{function}-{turn}'


def generate_all(holder, todo, outs, args, path, device, stats, label):
    """Greedy answers for (key, prompt) pairs, sorted by length, saved after every batch so a stopped run resumes."""
    if not todo:
        return
    if 'model' not in holder:
        import torch
        from transformers import AutoModelForCausalLM
        holder['model'] = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float16).to(device).eval()
    todo = sorted(todo, key=lambda kp: len(kp[1]))
    started, batches = time.time(), 0
    for first in range(0, len(todo), args.batch):
        part = todo[first:first + args.batch]
        for (key, _), answer in zip(part, generate(holder['model'], holder['tok'], [p for _, p in part], args.answer, device)):
            outs[key] = answer
            stats['tokens'] += len(answer)
        batches += 1
        save(path, {key_of(*k): v for k, v in outs.items()})
        print(f'{label}: {len(outs)} answers saved, {stats["tokens"] / max(time.time() - stats["started"], 1e-9):.1f} tok/s', flush=True)
        if batches % 10 == 0:
            free_cache(device)


def answers(args):
    import torch
    from transformers import AutoTokenizer
    out = args.out_dir
    items = json.loads((out / 'sessions.json').read_text())
    by = {(i['session'], i['function'], i['turn']): i for i in items}
    talks = sorted({(s, f) for s, f, _ in by})
    if args.only:
        talks = talks[:args.only]
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    end = tok.convert_tokens_to_ids(END)
    holder = dict(tok=tok)
    stats = dict(tokens=0, started=time.time())
    keys = {(s, f, t): by[(s, f, t)] for s, f in talks for t in range(TURNS)}

    partial = out / 'apart.partial.json'
    outs = {tuple(map(int, k.split('-'))): v for k, v in json.loads(partial.read_text()).items()} if partial.exists() else {}
    todo = [(k, apart_prompt(tok, item)) for k, item in keys.items() if k not in outs]
    generate_all(holder, todo, outs, args, partial, device, stats, 'apart')
    rows = [dict(prompt=apart_prompt(tok, keys[k]), output=outs[k], part='dev', session=k[0], function=k[1], place=k[1] * TURNS + k[2], turn=k[2])
            for k in sorted(keys)]
    save(out / 'apart.json', rows)
    partial.unlink(missing_ok=True)
    print('apart.json:', len(rows), 'rows', flush=True)

    partial = out / 'chat.partial.json'
    outs = {tuple(map(int, k.split('-'))): v for k, v in json.loads(partial.read_text()).items()} if partial.exists() else {}
    for turn in range(TURNS):
        todo = []
        for s, f in talks:
            talk = [by[(s, f, t)] for t in range(TURNS)]
            prompt = chat_prompt(tok, talk, {t: outs[(s, f, t)] for t in range(turn) if (s, f, t) in outs}, turn, end)
            if (s, f, turn) not in outs:
                todo.append(((s, f, turn), prompt))
        generate_all(holder, todo, outs, args, partial, device, stats, f'chat turn {turn}')
    rows = []
    for s, f in talks:
        talk = [by[(s, f, t)] for t in range(TURNS)]
        for t in range(TURNS):
            prompt = chat_prompt(tok, talk, {k: outs[(s, f, k)] for k in range(t)}, t, end)
            rows.append(dict(prompt=prompt, output=outs[(s, f, t)], part='dev', session=s, function=f, place=f * TURNS + t, turn=t))
    save(out / 'chat.json', rows)
    partial.unlink(missing_ok=True)
    print('chat.json:', len(rows), 'rows;', round(stats['tokens'] / max(time.time() - stats['started'], 1e-9), 1), 'tok/s overall', flush=True)


# ---- scoring --------------------------------------------------------------------------------------------------------

def arm_maker(arm, memory, plain, kept):
    if arm == 'today':
        return lambda prompt: plain(prompt)
    if arm == 'always':
        return lambda prompt: kept(prompt, memory, needed=-1.0)
    return lambda prompt: kept(prompt, memory)


def walk_request(adapt, text, looks, words, make):
    """One request walked by adapt.walk with the arm's object in place of adapt.CopiedGuess; then the rest of its answer is
    added to that object, so a shared memory learns the whole answer."""
    made = []

    def factory(prompt):
        obj = make(prompt)
        made.append(obj)
        return obj

    real = adapt.CopiedGuess
    adapt.CopiedGuess = factory
    try:
        result = adapt.walk([text], looks, words, None)[0]
    finally:
        adapt.CopiedGuess = real
    own = made[0]
    for token in text.output[len(own.text) - len(text.prompt):]:
        own.add(token)
    return result


def run_arm(adapt, arm, texts, rows, found, words, answer, end):
    from compiler.copied_guess import CopiedGuess as plain, CopyMemory, KeptCopies
    shared = CopyMemory(limit=MEMORY_LIMIT) if arm in ('always', 'proven') else None
    memory, current, offset, recs = shared, None, 0, []
    for text, row in zip(texts, rows):
        if arm == 'proven emptied' and row['session'] != current:
            current, memory = row['session'], CopyMemory(limit=MEMORY_LIMIT)
        n = len(text.output)
        looks = tuple(a[offset:offset + n] for a in found)
        offset += n
        make = arm_maker(arm, memory, plain, KeptCopies)
        result = walk_request(adapt, text, looks, words, make)
        copied = sum('copy' in step[3:] or 'copy2' in step[3:] for step in result['trace'])
        recs.append(dict(session=row['session'], place=row['place'], turn=row['turn'], tokens=result['tokens'], steps=result['steps'],
                         copied=copied, hit=len(text.output) >= answer and text.output[-1] != end,
                         memory=None if memory is None else len(memory)))
    return recs


def group(recs, key):
    out = defaultdict(lambda: [0, 0])
    for r in recs:
        out[key(r)][0] += r['tokens']
        out[key(r)][1] += r['steps']
    return out


def ratio(a, b):
    return (a[0] / a[1]) / (b[0] / b[1])


def paired(arm_recs, today_recs, keys):
    """Ratio of tokens a step over today on the sessions in keys, with the 95% interval over whole sessions."""
    from optimizer.serving.adapt import compare
    ga, gb = group(arm_recs, lambda r: r['session']), group(today_recs, lambda r: r['session'])
    keys = [k for k in keys if k in ga]
    if not keys:
        return None
    a = dict(tokens=[ga[k][0] for k in keys], steps=[ga[k][1] for k in keys])
    b = dict(tokens=[gb[k][0] for k in keys], steps=[gb[k][1] for k in keys])
    return dict(compare(a, b), sessions=keys)


def summarize(recs, sources, answer):
    out = {}
    today = recs['today']
    sessions = sorted({r['session'] for r in today})
    for arm in ARMS:
        rs = recs[arm]
        tokens = sum(r['tokens'] for r in rs)
        steps = sum(r['steps'] for r in rs)
        info = dict(tokens=tokens, steps=steps, tokens_a_step=tokens / steps, hit_limit=sum(r['hit'] for r in rs) / len(rs),
                    copied_share=sum(r['copied'] for r in rs) / steps, requests=len(rs))
        memories = [r['memory'] for r in rs if r['memory'] is not None]
        info['memory_len'] = memories[-1] if memories else None
        if arm != 'today':
            info.update(paired(rs, today, sessions))
            info['session_ratio'] = {s: ratio(group(rs, lambda r: r['session'])[s], group(today, lambda r: r['session'])[s]) for s in sessions}
            info['worst'] = min(info['session_ratio'].items(), key=lambda kv: kv[1])
            info['quarter'] = {q: ratio(group(rs, lambda r: r['place'] // 4)[q], group(today, lambda r: r['place'] // 4)[q])
                               for q in sorted({r['place'] // 4 for r in rs})}
            info['turn'] = {t: ratio(group(rs, lambda r: r['turn'])[t], group(today, lambda r: r['turn'])[t])
                            for t in sorted({r['turn'] for r in rs})}
            halves = dict(first=[s for s in sessions if s < SESSIONS // 2], second=[s for s in sessions if s >= SESSIONS // 2],
                          repo=[s for s in sessions if sources[s] == 'repo'], packages=[s for s in sessions if sources[s] == 'packages'])
            info['subsets'] = {name: paired(rs, today, keys) for name, keys in halves.items()}
        out[arm] = info
    return out


def score(args):
    import optimizer.serving.adapt as adapt
    from transformers import AutoTokenizer
    end = AutoTokenizer.from_pretrained(args.checkpoint).convert_tokens_to_ids(END)
    embedding, _ = adapt.load_embedding(args.checkpoint)
    first, ranked = adapt.load_first(args.first)
    second = adapt.load_second(args.second)
    words = ranked[:adapt.WORDS]
    sources = {i['session']: i['source'] for i in json.loads((args.out_dir / 'sessions.json').read_text())}
    report = dict(checkpoint=str(args.checkpoint), first=str(args.first), second=str(args.second), answer=args.answer, ways={})
    for way in WAYS:
        rows = json.loads((args.out_dir / f'{way}.json').read_text())[:args.limit]
        workload = adapt.Workload(args.out_dir / way)
        texts = workload.texts[:args.limit]
        found = adapt.looks(first, second, adapt.gather(workload, texts), embedding, words)
        recs = {arm: run_arm(adapt, arm, texts, rows, found, words, args.answer, end) for arm in ARMS}
        report['ways'][way] = summarize(recs, sources, args.answer)
    report['rule'] = {}
    for arm in ARMS[1:]:
        apart, chat = report['ways']['apart'][arm], report['ways']['chat'][arm]
        worst = min(min(apart['session_ratio'].values()), min(chat['session_ratio'].values()))
        report['rule'][arm] = dict(passed=bool(apart['ratio'] >= 1.03 and apart['low'] > 1 and worst >= 0.99), worst_session=worst)
    tmp = args.out.with_name(args.out.name + '.tmp')
    tmp.write_text(json.dumps(report, indent=1))
    tmp.replace(args.out)
    for way in WAYS:
        print(way)
        for arm in ARMS:
            i = report['ways'][way][arm]
            ratio_text = '-' if arm == 'today' else f'{i["ratio"]:.4f} [{i["low"]:.4f}, {i["high"]:.4f}] worst {i["worst"][1]:.4f} (s{i["worst"][0]})'
            print(f'  {arm:15s} tok/step {i["tokens_a_step"]:.3f} tokens {i["tokens"]} steps {i["steps"]} hit {i["hit_limit"]:.3f} '
                  f'copied {i["copied_share"]:.3f} mem {i["memory_len"]}  ratio {ratio_text}', flush=True)
    for arm in ARMS[1:]:
        print(arm, 'rule', 'PASS' if report['rule'][arm]['passed'] else 'FAIL', report['rule'][arm], flush=True)
    print('wrote', args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    req = sub.add_parser('requests')
    req.add_argument('out_dir', type=Path)
    req.add_argument('--seed', type=int, default=1)
    ans = sub.add_parser('answers')
    ans.add_argument('checkpoint')
    ans.add_argument('out_dir', type=Path)
    ans.add_argument('--answer', type=int, default=320)
    ans.add_argument('--batch', type=int, default=8)
    ans.add_argument('--only', type=int, default=0, help=argparse.SUPPRESS)
    sco = sub.add_parser('score')
    sco.add_argument('out_dir', type=Path)
    sco.add_argument('--checkpoint', required=True)
    sco.add_argument('--first', type=Path, required=True)
    sco.add_argument('--second', type=Path, required=True)
    sco.add_argument('--out', type=Path, required=True)
    sco.add_argument('--limit', type=int, default=1000000)
    sco.add_argument('--answer', type=int, default=320)
    args = parser.parse_args()
    if args.command == 'requests':
        requests(args)
    elif args.command == 'answers':
        if not 1 <= args.batch <= 128:
            parser.error('--batch must be 1 to 128')
        answers(args)
    else:
        score(args)


if __name__ == '__main__':
    main()

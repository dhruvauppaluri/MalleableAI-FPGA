"""Standard quality tests: the integer model of the card against the floating-point model it came from.

    prepare   parquet or JSON lines as downloaded -> one JSON file a task (needs pyarrow for parquet)
    run       one task with one model, a file of results (goes on where it stopped)
    follow    the answers of one model -> a task in which every model reads them and predicts each next token
    report    both models side by side, with 95% intervals over questions
    variants  forms of the integer model side by side, each against the floating model and against the first form

The integer model is sim/batched_reference.py: the arithmetic of the card, bit for bit. Local files only.
Rules, fixed before any question was seen: docs/v2/evidence/quality-tasks/RULES.md.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

WINDOW = 1024
ANSWER = 512
SHIFTS = Path('docs/v2/evidence/kv8-20261223/qwen3-0.6b-shifts.npy')


def rows_of(path):
    if path.suffix == '.parquet':
        import pyarrow.parquet
        return pyarrow.parquet.read_table(path).to_pylist()
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def choice(row):
    """One form for the questions of ARC and of MMLU: question, options, index of the right one."""
    if 'choices' in row:
        return dict(question=row['question'], options=list(row['choices']['text']),
                    right=list(row['choices']['label']).index(row['answerKey']))
    return dict(question=row['question'], options=[row[f'option_{c}'] for c in 'abcd'], right='ABCD'.index(row['answer']))


def number(text):
    """The last number of an answer, without signs of money and thousands, or None."""
    found = re.findall(r'-?\d[\d,]*(?:\.\d+)?', text.replace('$', ''))
    if not found:
        return None
    value = float(found[-1].replace(',', ''))
    return int(value) if value.is_integer() else value


def prepare(args):
    rows = rows_of(args.source)
    if args.kind == 'text':
        items = [dict(text=''.join(row['text'] for row in rows))]
    elif args.kind == 'choice':
        items = [choice(row) for row in rows]
    else:
        items = [dict(question=row['question'], right=number(row['answer'].split('####')[-1])) for row in rows]
    data = dict(kind=args.kind, source=args.source.name, sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                items=items)
    args.output.write_text(json.dumps(data, ensure_ascii=False))
    print(args.output.name, args.kind, len(items), 'items')


def follow(args):
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    task = json.loads(args.task.read_text())
    prompts = prompts_of(task, tokenizer)[0]
    rows = sorted((json.loads(x) for x in args.answers.read_text().splitlines()), key=lambda r: r['item'])
    data = dict(kind='follow', source=task['source'], sha256=task['sha256'],
                items=[dict(tokens=prompts[r['item']] + r['tokens'], start=len(prompts[r['item']])) for r in rows])
    args.output.write_text(json.dumps(data))
    print(args.output.name, len(rows), 'answers,', sum(len(r['tokens']) for r in rows), 'tokens')


def prompts_of(task, tokenizer):
    """Token lists, and for choices the tokens of the letters."""
    if task['kind'] == 'follow':
        return [item['tokens'] for item in task['items']], None
    if task['kind'] == 'text':
        ids = tokenizer(task['items'][0]['text']).input_ids
        return [ids[i:i + WINDOW + 1] for i in range(0, len(ids) - WINDOW, WINDOW)], None
    if task['kind'] == 'choice':
        letters = [tokenizer.encode(' ' + c, add_special_tokens=False) for c in 'ABCDE']
        if any(len(x) != 1 for x in letters):
            raise ValueError('a letter is not one token')
        texts = [item['question'].strip() + ''.join(f'\n{c}. {o}' for c, o in zip('ABCDE', item['options'])) + '\nAnswer:'
                 for item in task['items']]
        return [tokenizer(t).input_ids for t in texts], [x[0] for x in letters]
    ask = '\nSolve this step by step. End with the final answer as one number after "Answer:".'
    return [tokenizer.apply_chat_template([dict(role='user', content=item['question'].strip() + ask)], tokenize=True,
                                          add_generation_prompt=True, enable_thinking=False, return_dict=False)
            for item in task['items']], None


class Integer:
    """The model of the card."""

    def __init__(self, args):
        from sim.batched_reference import BatchedReference, library
        from sim.qwen_checkpoint import load_qwen
        spec, weights = load_qwen(args.checkpoint, 28, args.room)
        # As on the card, unless a form asks for more: a cache of Q16 words, the second weight image, the full head.
        spec.update(compact_tied=True, residual_projection=True, weight_correction='two-images' in args.form,
                    kv_shifts=None if 'wide-cache' in args.form else np.load(args.shifts))
        if 'full-head' not in args.form:
            spec['head_basis'] = np.load(args.head_basis)
        self.model = BatchedReference(spec, weights, library(args.library), device=args.device)

    def losses(self, prompts, targets):
        """For each prompt, the losses of its targets (one a position, or several at the last)."""
        self.model.start(len(prompts), max(map(len, prompts)))
        states = self.model.forward(dict(enumerate(prompts)))
        ends = np.cumsum([len(p) for p in prompts])
        if np.ndim(targets[0]) == 0:                    # letters
            picked, largest, loss = self.model.head(states[ends - 1], np.tile(targets, (len(prompts), 1)))
            return [(largest[i], loss[i]) for i in range(len(prompts))]
        picked, largest, loss = self.model.head(states, np.concatenate(targets))
        return [(largest[e - len(p):e], loss[e - len(p):e]) for e, p in zip(ends, prompts)]

    def write(self, prompts, limit, ends):
        self.model.start(len(prompts), max(map(len, prompts)) + limit)
        states = self.model.forward(dict(enumerate(prompts)))
        last = self.model.head(states[np.cumsum([len(p) for p in prompts]) - 1])[0]
        answers, live = [[] for _ in prompts], list(range(len(prompts)))
        while True:
            for i, token in zip(live, last):
                answers[i].append(int(token))
            live = [i for i in live if answers[i][-1] not in ends and len(answers[i]) < limit]
            if not live:
                return answers
            last = self.model.head(self.model.forward({i: answers[i][-1:] for i in live}))[0]


class Floating:
    """The checkpoint in float32."""

    def __init__(self, args):
        import torch
        import transformers
        self.torch, self.device = torch, args.device
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            args.checkpoint, local_files_only=True, dtype=torch.float32).to(args.device).eval()

    def losses(self, prompts, targets):
        torch, out = self.torch, []
        with torch.inference_mode():
            for i, prompt in enumerate(prompts):
                ids = torch.tensor([prompt], device=self.device)
                letters = np.ndim(targets[0]) == 0
                logits = self.model(ids, use_cache=False, logits_to_keep=1 if letters else 0).logits[0]
                loss = -torch.log_softmax(logits, -1)
                if letters:
                    out.append((int(logits[0].argmax()), loss[0, list(targets)].cpu().numpy()))
                else:
                    want = torch.tensor(targets[i], device=self.device)
                    out.append((logits.argmax(-1).cpu().numpy(), loss.gather(1, want[:, None])[:, 0].cpu().numpy()))
        return out

    def write(self, prompts, limit, ends):
        torch, longest = self.torch, max(map(len, prompts))
        ids = torch.tensor([[ends[0]] * (longest - len(p)) + list(p) for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (longest - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        with torch.inference_mode():
            out = self.model.generate(ids, attention_mask=mask, max_new_tokens=limit, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, eos_token_id=list(ends), pad_token_id=ends[0])
        answers = []
        for row in out[:, longest:].tolist():
            stop = next((i for i, t in enumerate(row) if t in ends), len(row) - 1)
            answers.append(row[:stop + 1])
        return answers


def run(args):
    import transformers
    task = json.loads(args.task.read_text())
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    prompts, letters = prompts_of(task, tokenizer)
    if args.limit:
        prompts = prompts[:args.limit]
    done = [json.loads(x) for x in args.output.read_text().splitlines()] if args.output.exists() else []
    seen = {row['item'] for row in done}
    # Similar lengths together; the order does not change a result.
    left = sorted((i for i in range(len(prompts)) if i not in seen), key=lambda i: (len(prompts[i]), i))
    model, start = (Integer if args.model == 'integer' else Floating)(args), time.time()
    ends = (tokenizer.convert_tokens_to_ids('<|im_end|>'), tokenizer.convert_tokens_to_ids('<|endoftext|>'))
    with args.output.open('a') as out:
        for first in range(0, len(left), args.batch):
            part = left[first:first + args.batch]
            texts = [prompts[i] for i in part]
            if task['kind'] == 'text':
                rows = [dict(top=np.asarray(top).tolist(), loss=np.round(loss, 6).tolist())
                        for top, loss in model.losses([t[:-1] for t in texts], [t[1:] for t in texts])]
            elif task['kind'] == 'follow':
                rows = [dict(top=np.asarray(top)[task['items'][i]['start'] - 1:].tolist(),
                             loss=np.round(loss[task['items'][i]['start'] - 1:], 6).tolist())
                        for i, (top, loss) in zip(part, model.losses([t[:-1] for t in texts], [t[1:] for t in texts]))]
            elif task['kind'] == 'choice':
                rows = [dict(loss=np.round(loss, 6).tolist()) for _, loss in model.losses(texts, letters)]
            else:
                rows = [dict(tokens=a, text=tokenizer.decode(a, skip_special_tokens=True))
                        for a in model.write(texts, ANSWER, ends)]
            for i, row in zip(part, rows, strict=True):
                out.write(json.dumps(dict(item=i, **row), ensure_ascii=False) + '\n')
            out.flush()
            print(f'{first + len(part)} of {len(left)}, {time.time() - start:.0f} s', flush=True)


def interval(values, seed=0):
    """Mean and 95% bootstrap interval over the first axis."""
    values = np.asarray(values, float)
    draws = np.random.default_rng(seed).integers(0, len(values), size=(10000, len(values)))
    means = values[draws].mean(1)
    return [float(values.mean()), *(float(x) for x in np.quantile(means, (0.025, 0.975)))]


def compare(task, integer, floating):
    """Numbers of one task from the rows of both models."""
    if set(integer) != set(floating):
        raise ValueError('the two models did not run the same items')
    items = sorted(integer)
    if task['kind'] == 'text':
        a, b = (np.array([rows[i]['loss'] for i in items]) for rows in (integer, floating))
        same = np.array([[x == y for x, y in zip(integer[i]['top'], floating[i]['top'], strict=True)] for i in items])
        return dict(windows=len(items), tokens=a.size, loss=dict(integer=a.mean(), floating=b.mean()),
                    perplexity=dict(integer=np.exp(a.mean()), floating=np.exp(b.mean())),
                    loss_difference=interval((a - b).mean(1)), same_next_token=interval(same.mean(1)))
    if task['kind'] == 'choice':
        def answer(rows, i):
            return int(np.argmin(rows[i]['loss'][:len(task['items'][i]['options'])]))
    else:
        def answer(rows, i):
            return number(rows[i]['text'])
    given = [[answer(rows, i) for i in items] for rows in (integer, floating)]
    right = [np.array([x == task['items'][i]['right'] for x, i in zip(g, items)], float) for g in given]
    return dict(questions=len(items), right=dict(integer=right[0].mean(), floating=right[1].mean()),
                difference=interval(right[0] - right[1]), same_answer=float(np.mean([x == y for x, y in zip(*given)])),
                only_integer_right=int(((right[0] == 1) & (right[1] == 0)).sum()),
                only_floating_right=int(((right[0] == 0) & (right[1] == 1)).sum()))


def together(tasks, integer, floating):
    """Several forms of the same questions (languages): the interval draws whole questions, all their forms at once."""
    right = []
    for rows in (integer, floating):
        right.append(np.array([[int(np.argmin(r[i]['loss'][:len(item['options'])])) == item['right']
                                for i, item in enumerate(task['items'])] for task, r in zip(tasks, rows, strict=True)], float))
    return dict(forms=len(tasks), questions=right[0].shape[1], right=dict(integer=right[0].mean(), floating=right[1].mean()),
                difference=interval((right[0] - right[1]).mean(0)))


def report(args):
    result, kept = {}, {}
    for path in args.tasks:
        rows = [{r['item']: r for r in map(json.loads, (args.results / f'{path.stem}.{m}.jsonl').read_text().splitlines())}
                for m in ('integer', 'floating')]
        task = json.loads(path.read_text())
        result[path.stem] = dict(source=task['source'], sha256=task['sha256'], **compare(task, *rows))
        kept[path.stem] = task, *rows
    if args.together:
        parts = [kept[name] for name in kept if name.startswith(args.together + '-')]
        result[args.together] = together(*([p[i] for p in parts] for i in range(3)))
    args.output.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))


def variants(args):
    task, result = json.loads(args.task.read_text()), {}
    rows = {}
    for path in (args.floating, *args.forms):
        rows[path.name.removesuffix('.jsonl')] = {r['item']: r for r in map(json.loads, path.read_text().splitlines())}
    names = list(rows)
    items = sorted(set.intersection(*(set(r) for r in rows.values())))
    base = None
    for name in names:
        if task['kind'] == 'follow':
            loss = np.array([np.mean(rows[name][i]['loss']) - np.mean(rows[names[0]][i]['loss']) for i in items])
            same = [np.equal(rows[name][i]['top'], rows[names[0]][i]['top']) for i in items]
            values, extra = loss, dict(same_next_token=float(np.concatenate(same).mean()))
        else:
            values = np.array([number(rows[name][i]['text']) == task['items'][i]['right'] for i in items], float)
            extra = dict(right=float(values.mean()))
            if name == names[0]:
                floating = values
            values = values - floating
        result[name] = dict(items=len(items), **extra, against_floating=interval(values))
        if name != names[0]:
            base = values if base is None else base
            result[name]['against_first_form'] = interval(values - base)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + '\n')
    for name, x in result.items():
        print(name, json.dumps(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    a = commands.add_parser('prepare')
    a.add_argument('kind', choices=('text', 'choice', 'number'))
    a.add_argument('source', type=Path)
    a.add_argument('output', type=Path)
    a.set_defaults(call=prepare)
    a = commands.add_parser('run')
    a.add_argument('model', choices=('integer', 'floating'))
    a.add_argument('task', type=Path)
    a.add_argument('output', type=Path)
    a.add_argument('--checkpoint', type=Path, required=True)
    a.add_argument('--head-basis', type=Path)
    a.add_argument('--library', type=Path, default=Path('build/batched.so'))
    a.add_argument('--device', default='cpu')
    a.add_argument('--form', nargs='*', default=[], choices=('wide-cache', 'two-images', 'full-head'))
    a.add_argument('--shifts', type=Path, default=SHIFTS, help='scales of the byte cache')
    a.add_argument('--room', type=int, default=2048)
    a.add_argument('--batch', type=int, default=16)
    a.add_argument('--limit', type=int)
    a.set_defaults(call=run)
    a = commands.add_parser('follow')
    a.add_argument('task', type=Path)
    a.add_argument('answers', type=Path)
    a.add_argument('output', type=Path)
    a.add_argument('--checkpoint', type=Path, required=True)
    a.set_defaults(call=follow)
    a = commands.add_parser('variants')
    a.add_argument('task', type=Path)
    a.add_argument('floating', type=Path)
    a.add_argument('forms', type=Path, nargs='+')
    a.add_argument('--output', type=Path)
    a.set_defaults(call=variants)
    a = commands.add_parser('report')
    a.add_argument('results', type=Path)
    a.add_argument('output', type=Path)
    a.add_argument('tasks', type=Path, nargs='+')
    a.add_argument('--together', help='also give NAME-* as forms of the same questions')
    a.set_defaults(call=report)
    args = parser.parse_args()
    args.call(args)


if __name__ == '__main__':
    main()

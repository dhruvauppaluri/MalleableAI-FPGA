"""Tables of `people_run` on tasks (GSM8K, Spec-Bench): rates of delivered tokens with intervals over the questions, and the score of a task's answers.

  python -m tools.f2.bench_table OUT.json [--group kind|prompt] [--pairs full:plain,full:network]
  python -m tools.f2.bench_table OUT.json --task gsm8k.json --checkpoint DIR --others integer.jsonl floating.jsonl

Delivered tokens are those of the answer after its first; what the last step computes past the end does not count.
"""
import argparse
import json
from pathlib import Path

from tools.f2.people_table import gain, medians, rate

KINDS = dict.fromkeys('writing roleplay reasoning math coding extraction stem humanities'.split(), 'chat, two turns')
LENGTHS = (256, 512, 1024, 2048, 4096)


def delivered(rows, texts):
    out = []
    for row in rows:
        first, stop = texts[f"{row['person']}-{row['chat']}"]['spans'][row['turn']]
        if stop - first > 1:                       # an answer of one token has no decoding time
            out.append(dict(row, made=min(row['made'], stop - first - 1)))
    return out


def table(rows, pairs):
    arms = medians(rows)
    people = sorted(set.intersection(*(set(a) for a in arms.values())))
    every = {arm: [r for p in people for r in by[p]] for arm, by in arms.items()}
    out = dict(questions=len(people), rate={arm: rate(r) for arm, r in every.items()},
               tokens_a_step={arm: sum(x['made'] for x in r) / sum(x['steps'] for x in r) for arm, r in every.items()},
               gains={pair: gain(*(arms[a] for a in pair.split(':')), people) for pair in pairs if set(pair.split(':')) <= set(arms)})
    if 'full' in arms and 'plain' in arms:
        each = sorted(rate(arms['full'][p]) / rate(arms['plain'][p]) for p in people)
        out['each'] = dict(lowest=each[0], median=each[len(each) // 2], highest=each[-1], slower=sum(x < 1 for x in each))
    first = [r['first_ms'] for r in every.get('full', []) if 'first_ms' in r]
    if first:
        out['first_ms'] = dict(median=sorted(first)[len(first) // 2], most=max(first))
    return out


def score(args, texts):
    from tokenizers import Tokenizer
    from tools.quality_bench import compare
    tokenizer, task = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json')), json.loads(args.task.read_text())
    card = {}
    for i in range(len(task['items'])):
        text = texts[f'{args.task.stem}-{i}-0']
        card[i] = dict(text=tokenizer.decode(text['prompt'][slice(*text['spans'][0])], skip_special_tokens=True))
    out = {}
    for path in args.others:
        other = {row['item']: row for row in map(json.loads, path.read_text().splitlines())}
        found = compare(task, card, other)
        out[path.name] = dict(questions=found['questions'], card=found['right']['integer'], other=found['right']['floating'],
                              difference=found['difference'], same_answer=found['same_answer'])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('--group', choices=('kind', 'prompt'))
    parser.add_argument('--pairs', default='full:plain,full:network,full:copies,network:plain,copies:plain')
    parser.add_argument('--task', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--others', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    data = json.loads(args.output.read_text())
    rows, groups = delivered(data['runs'], data['texts']), {}
    pairs = args.pairs.split(',')
    found = dict(all=table(rows, pairs))
    if args.group == 'kind':
        for row in rows:
            groups.setdefault(KINDS.get(row['subject'], row['subject']), []).append(row)
    elif args.group == 'prompt':
        for row in rows:
            groups.setdefault(f"up to {next(n for n in LENGTHS if row['prompt'] <= n)}", []).append(row)
    found.update({name: table(group, pairs) for name, group in groups.items()})
    if args.task:
        found['score'] = score(args, data['texts'])
    print(json.dumps(found, indent=1))


if __name__ == '__main__':
    main()

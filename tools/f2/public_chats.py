"""Choose chats written by people from OpenAssistant's oasst1 (Apache 2.0) for `people_run`, at random and by length alone.

  python -m tools.f2.public_chats TREES.jsonl.gz OUT_DIR --checkpoint DIR [--threads 60] [--people 24] [--seed 20261229]

Two sets, no tree in both:
  threads.json   one chat each, with three messages by people: a random path of a tree that has one. Nearly always different people wrote
                 the messages of one thread, so a thread is a conversation and not a person.
  people.json    four chats each, the first messages of four trees that one person began. Later messages of a tree are mostly by others, so left out.
Only the people's messages are used; the answers in the chat are the card's own, as in the other tests. The files hold the texts and stay private;
chosen.json holds the ids of the messages, which is enough to make them again.
"""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import random

CHATS, TURNS = 4, 3
LONGEST = 1200                                     # tokens the people type in one chat; with three answers this is far below the 4,094 of the program


def paths(message, before=()):
    """Every way from the first message to a last one."""
    before = (*before, message)
    replies = message.get('replies') or []
    if not replies:
        yield before
    for reply in replies:
        yield from paths(reply, before)


def choose(trees, count, threads=60, people=24, seed=20261229):
    """(threads, people) in the form of `people_run`, with ids. count(texts) -> tokens the texts of one chat have."""
    draw = random.Random(seed)
    trees = sorted((t for t in trees if not t['prompt'].get('deleted')), key=lambda t: t['message_tree_id'])
    begun = collections.defaultdict(list)
    for tree in trees:
        begun[tree['prompt']['user_id']].append(tree)

    def chat(messages):
        return dict(subject=messages[0]['lang'], turns=[m['text'] for m in messages], ids=[m['message_id'] for m in messages])

    names, used, chosen = sorted(begun), set(), []
    draw.shuffle(names)
    for name in names:
        if len(chosen) == people:
            break
        fit = [t for t in begun[name] if count([t['prompt']['text']]) <= LONGEST]
        if len(fit) >= CHATS:
            mine = draw.sample(fit, CHATS)
            used |= {t['message_tree_id'] for t in mine}
            chosen.append(dict(person=f'oasst-p{len(chosen):02}', chats=[chat([t['prompt']]) for t in mine]))
    order, talks = trees[:], []
    draw.shuffle(order)
    for tree in order:
        if len(talks) == threads:
            break
        if tree['message_tree_id'] in used:
            continue
        ways = [[m for m in way if m['role'] == 'prompter'][:TURNS] for way in paths(tree['prompt'])]
        ways = [way for way in ways if len(way) == TURNS and count([m['text'] for m in way]) <= LONGEST]
        if ways:
            talks.append(dict(person=f'oasst-t{len(talks):02}', chats=[chat(draw.choice(ways))]))
    if len(chosen) < people or len(talks) < threads:
        raise ValueError(f'only {len(chosen)} people and {len(talks)} threads fit')
    return talks, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trees', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=60)
    parser.add_argument('--people', type=int, default=24)
    parser.add_argument('--seed', type=int, default=20261229)
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json'))
    with gzip.open(args.trees, 'rt', encoding='utf-8') as file:
        trees = [json.loads(line) for line in file]
    threads, people = choose(trees, lambda texts: sum(len(tokenizer.encode(t, add_special_tokens=False).ids) for t in texts), args.threads, args.people, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (('threads', threads), ('people', people)):
        (args.output / f'{name}.json').write_text(json.dumps(rows, ensure_ascii=False) + '\n')
        chats = [c for row in rows for c in row['chats']]
        print(name, len(rows), 'with', len(chats), 'chats,', sum(len(c['turns']) for c in chats), 'messages;', dict(collections.Counter(c['subject'] for c in chats).most_common()))
    (args.output / 'chosen.json').write_text(json.dumps(dict(
        source='OpenAssistant/oasst1, 2023-04-12_oasst_ready.trees.jsonl.gz', sha256=hashlib.sha256(args.trees.read_bytes()).hexdigest(), seed=args.seed,
        **{name: [[c['ids'] for c in row['chats']] for row in rows] for name, rows in (('threads', threads), ('people', people))}), indent=1) + '\n')


if __name__ == '__main__':
    main()

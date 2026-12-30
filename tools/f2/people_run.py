"""Chats of several people on one loaded program (ADR-0028), every part of the guessing switched off in turn, and with the wrong person's words.

  python -m tools.f2.people_run words PEOPLE.json... OUT.json --checkpoint DIR                      what they type, as tokens
  python -m tools.f2.people_run bench QUESTIONS.jsonl... OUT.json --checkpoint DIR                  Spec-Bench questions, or a task of quality_bench
  python -m tools.f2.people_run run PROGRAM OUT.json --people P.json --arms A,B,... --card PCI --checkpoint DIR
                                    [--rows ROWS.npz] [--rule RULE.json] [--texts OTHER_OUT.json] [--repeat 1] [--tokens 160]

Every arm answers every turn, and the answers must be the same tokens: an arm can only change the speed. A person's chats run in order; a chat
stays in the cache, and the person's last words go from one chat to the next. Arms:
  plain       no guesses, one position a step              list       copies, and the list follows the prompt and the person
  network     the guessers, deployed list, no copies       full       the same with the table of steps
  copies      the guessers, deployed list, copies          full-list / full-copies    full without the live list / without copies
  prompt      full, the list follows the prompt alone      stranger   full, the list follows another person at the same place in their talks
  typed       full, and every message is read while it is typed: after every word as if it were sent there; the clock starts when it is sent
  ceiling     every guess right, from the known answer: what the card could do at most, not a speed anyone gets
`stranger` needs the texts of all people, so it runs after them.
"""
import argparse
import json
from pathlib import Path
import time

TOKENS = 160
ASK = '\nSolve this step by step. End with the final answer as one number after "Answer:".'      # as tools/quality_bench.py asks
TAIL = [151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]                # what ends a message: <|im_end|> to the empty thought
ARMS = {                                           # copies, list, table
    'plain': None, 'network': (False, None, False), 'copies': (True, None, False), 'list': (True, 'own', False), 'full': (True, 'own', True),
    'full-list': (True, None, True), 'full-copies': (False, 'own', True), 'prompt': (True, 'prompt', True), 'stranger': (True, 'stranger', True),
    'typed': (True, 'own', True), 'ceiling': (True, None, False), 'only-copies': (True, None, False)}
FILLER = 151935                                    # the last row of the vocabulary, which the tokenizer never uses


class Known:
    """In place of copied guesses: the answer itself."""
    better = True

    def __init__(self, prompt, answer):
        self.text, self.answer = len(prompt), [*answer, 0, 0, 0]
        self.start = self.text

    def add(self, token):
        self.text += 1

    def find(self, *then):
        at = self.text - self.start + len(then)
        return self.answer[at] if at < len(self.answer) else 0

    def score(self, *_):
        pass


def words(args):
    from tokenizers import Tokenizer
    from tools.f2.resident_run import turn_text
    tokenizer = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json'))
    people = [person for path in args.people for person in json.loads(path.read_text())]
    out = [dict(person=p['person'], chats=[dict(subject=c['subject'], turns=[tokenizer.encode(turn_text(text, not i), add_special_tokens=False).ids
                                                                             for i, text in enumerate(c['turns'])]) for c in p['chats']]) for p in people]
    args.output.write_text(json.dumps(out) + '\n')
    turns = [t for p in out for c in p['chats'] for t in c['turns']]
    print(len(out), 'people,', sum(len(p['chats']) for p in out), 'chats,', len(turns), 'turns,', sum(map(len, turns)), 'typed tokens')


def bench(args):
    """Every question is a person of its own, so nothing goes from one question to the next."""
    from tokenizers import Tokenizer
    from tools.f2.resident_run import turn_text
    tokenizer, out, left_out = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json')), [], []
    for path in args.people:
        if path.suffix == '.jsonl':
            questions = [(f"spec-{q['question_id']}", q['category'], q['turns']) for q in map(json.loads, path.read_text().splitlines())]
        else:
            task = json.loads(path.read_text())
            questions = [(f'{path.stem}-{i}', path.stem, [item['question'].strip() + ASK]) for i, item in enumerate(task['items'])]
        for name, kind, turns in questions:
            typed = [tokenizer.encode(turn_text(text, not i), add_special_tokens=False).ids for i, text in enumerate(turns)]
            if sum(map(len, typed)) + len(typed) * (args.tokens + 1) > args.room:
                left_out.append(name)
                continue
            out.append(dict(person=name, chats=[dict(subject=kind, turns=typed)]))
    args.output.write_text(json.dumps(out) + '\n')
    print(len(out), 'questions,', sum(len(t) for p in out for t in p['chats'][0]['turns']), 'tokens; too long:', left_out)


def recent_after(recent, text, prompt, most):
    return list(dict.fromkeys(text[::-1] + prompt[::-1] + recent))[:most]


def run(args):
    from compiler.copied_guess import CopiedGuess, OnlyCopies
    from compiler.f2_card import CLOCK_HZ
    from compiler.guesser_list import follow
    from tools.f2.resident_run import RECENT, STOP, Session
    people, arms, done = json.loads(args.people.read_text()), args.arms.split(','), []
    texts = json.loads(args.texts.read_text())['texts'] if args.texts else {}      # name of a chat -> prompt (all of it) and spans of the answers
    seen = {}                                                                      # (person, chat, turn) -> what the list followed there

    def key(person, chat):
        return f"{person['person']}-{chat}"

    def talk(session, person, arm, repeat):
        resident, deployed, recent = session.resident, session.deployed, []
        for number, chat in enumerate(person['chats']):
            resident.forget()
            history, spans = [], []
            for turn, typed in enumerate(chat['turns']):
                prompt, before = history + typed, texts.get(key(person, number))
                known = before['prompt'][before['spans'][turn][0]:before['spans'][turn][1]] if before else None
                at, began = time.time(), time.perf_counter()
                if arm == 'plain':
                    text, cycles = resident.plain(prompt, len(known))              # known is needed: no stop token ends a plain run
                    text, row = text[:len(known)], dict(made=len(cycles), steps=len(cycles), cycles=sum(cycles))
                else:
                    copies, listed, table = ARMS[arm]
                    wanted = seen[session.stranger[person['person']], number, turn] if listed == 'stranger' else prompt if listed == 'prompt' else prompt + recent
                    chosen = follow(deployed, wanted) if listed else deployed
                    if arm == 'typed':
                        tail = TAIL if typed[-len(TAIL):] == TAIL else []
                        message = typed[:len(typed) - len(tail)]
                        for end in [*range(2, len(message), 2), len(message)]:     # about a word at a time, each waited for as a typist would
                            text = [*history, *message[:end], *tail][:-1]
                            while not resident.read(text, follow(deployed, text + recent)):
                                pass
                        while not resident.card.poll():
                            pass
                        at, began = time.time(), time.perf_counter()
                        chosen = follow(deployed, wanted)
                    asked = time.perf_counter()
                    got = resident.ask(prompt, args.tokens, copied=Known(prompt, known) if arm == 'ceiling' else (lambda: OnlyCopies(prompt, FILLER)) if arm == 'only-copies' else (lambda: CopiedGuess(prompt)) if copies else None, rule=session.rule if table else None,
                                       words=chosen if session.resident.rows else None, stop=STOP)
                    text = got.text[:args.tokens + 1]
                    ends = [i for i, token in enumerate(text) if token in STOP]
                    text = text[:ends[0] + 1] if ends else text
                    row = dict(made=len(got.text) - 1, steps=len(got.kinds), cycles=sum(got.step_cycles), kept=got.kept, first_ms=1000 * (asked - began + got.first_seconds),
                               list_ms=1000 * got.list_seconds, changed=sum(a != b for a, b in zip(chosen, deployed)), kinds=[k[1:] for k in got.kinds])
                    seen.setdefault((person['person'], number, turn), prompt + recent)
                if known is not None and text != known:
                    raise SystemExit(f"FAIL: {arm}, {key(person, number)}, turn {turn}: another text")
                spans.append((len(prompt), len(prompt) + len(text)))
                history, recent = prompt + text, recent_after(recent, text, prompt, RECENT)
                done.append(dict(row, arm=arm, person=person['person'], chat=number, turn=turn, subject=chat['subject'], prompt=len(prompt), repeat=repeat,
                                 at=at, wall_ms=1000 * (time.perf_counter() - began)))
            if key(person, number) not in texts:
                texts[key(person, number)] = dict(prompt=history, spans=spans)

    with Session(args) as session:
        session.deployed = list(session.resident.program.live.words)
        names = [p['person'] for p in people]
        session.stranger = {name: names[(i + len(names) // 2) % len(names)] for i, name in enumerate(names)}
        first, later = [a for a in arms if a not in ('stranger',)], [a for a in arms if a == 'stranger']
        for repeat in range(args.repeat):
            for group in (first, later):
                for i, person in enumerate(people):
                    turned = group[(i + repeat) % len(group):] + group[:(i + repeat) % len(group)] if group else []
                    if not all(key(person, n) in texts for n in range(len(person['chats']))):
                        turned = sorted(turned, key=lambda a: a in ('plain', 'ceiling'))      # these need the answer of another arm
                    for arm in turned:
                        talk(session, person, arm, repeat)
        load = session.load_seconds
    args.output.write_text(json.dumps(dict(load_seconds=load, runs=done, texts=texts)) + '\n')
    args.output.with_suffix('.texts.json').write_text(json.dumps(texts) + '\n')
    for arm in arms:
        rows = [r for r in done if r['arm'] == arm]
        print(f"{arm:12} {len(rows)} turns, {sum(r['made'] for r in rows)} tokens, {sum(r['made'] for r in rows) / sum(r['steps'] for r in rows):.3f} a step, "
              f"{sum(r['made'] for r in rows) * CLOCK_HZ / sum(r['cycles'] for r in rows):.1f} tokens/s")
    print('ALL ARMS AGREE, not yet checked against the reference')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    first = commands.add_parser('words')
    first.add_argument('people', type=Path, nargs='+')
    first.add_argument('output', type=Path)
    second = commands.add_parser('run')
    second.add_argument('program', type=Path)
    second.add_argument('output', type=Path)
    second.add_argument('--people', type=Path, required=True)
    second.add_argument('--arms', required=True)
    second.add_argument('--card', required=True)
    second.add_argument('--rows', type=Path)
    second.add_argument('--rule', type=Path)
    second.add_argument('--texts', type=Path)
    second.add_argument('--repeat', type=int, default=1)
    second.add_argument('--tokens', type=int, default=TOKENS, help='longest answer after its first token')
    third = commands.add_parser('bench')
    third.add_argument('people', type=Path, nargs='+')
    third.add_argument('output', type=Path)
    third.add_argument('--tokens', type=int, default=511)
    third.add_argument('--room', type=int, default=4090)
    for one in (first, second, third):
        one.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    globals()[args.command](args)


if __name__ == '__main__':
    main()

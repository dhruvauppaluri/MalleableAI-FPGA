"""One program that stays on the F2 card (ADR-0028): requests in order, chats of several turns, and a live chat.

  python -m tools.f2.resident_run prepare GUESSER.npz OUT.run --checkpoint DIR --shifts S.npy --head-basis B.npy     compile it, once
  python -m tools.f2.resident_run answers DAY.json REFS_DIR OUT.json                                                 the references of the requests, small
  python -m tools.f2.resident_run day   PROGRAM OUT.json --answers A.json ...                                        requests of day.py, every token checked
  python -m tools.f2.resident_run talks PROGRAM OUT.json --talks T.json ...                                          scripted chats, with and without the kept conversation
  python -m tools.f2.resident_run chat  PROGRAM ...                                                                  type to the card
  python -m tools.f2.resident_run check OUT.json REFS_DIR                                                            talks against `text_run reference` of whole transcripts

... are --card PCI --checkpoint DIR --rows ROWS.npz [--rule RULE.json]. `talks` writes OUT.texts.json for text_run (--decode-steps 0).
The word list follows the prompt and the person's last words (compiler/guesser_list.py). Tokens/s count from the first token's result to the
last token's, on the card's clock, the host's work between steps included. `first_ms` is on the host's clock, from the request to its first token,
with everything before it: the word list, the new tokens and reading them.
"""
import argparse
from array import array
from dataclasses import replace
import gc
import json
from pathlib import Path
import pickle
import statistics
import time

import numpy as np

RECENT = 3000
STOP = (151645, 151643)                            # <|im_end|>, <|endoftext|>


def prepare(args):
    from compiler.fabric import FabricConfig
    from compiler.scaled_decoder import compile_scaled_decoder
    from optimizer.serving.guesser_export import load
    from tools.f2.text_run import workload
    args.plain_weights = True
    spec, weights = workload(args, args.capacity)
    if args.head_basis:
        spec['head_basis'] = np.load(args.head_basis)
    guesser = load(args.guesser, round(spec.get('rms_norm_eps', 1e-6) * (1 << 32)))
    built = compile_scaled_decoder(spec, weights, (0,), args.capacity - 1, FabricConfig(active_columns=8, active_lanes=16, exec_mode='gemv'),
                                   stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=6, sides=3, batched=True,
                                   guesser=guesser, joined=True, spans=True, resident=True)
    built = replace(built, memory=bytes(memoryview(array('I', built.memory)).cast('B')))
    with open(args.program, 'wb') as file:
        pickle.dump(dict(program=built, version=7), file, protocol=5)
    print(args.program, f'{len(built.memory) / 1e6:.0f} MB, {built.live.capacity} positions, commands a part:', {k: len(v[0]) for k, v in built.live.templates.items()})


def answers(args):
    out = []
    for request in json.loads(args.day.read_text()):
        data = np.load(args.refs / f"{request['name']}.npz")
        prompt, picked = data['prompt'].tolist(), data['picked'].tolist()
        out.append(dict(request, ids=prompt, answer=picked[len(prompt) - 1:][:request['tokens'] + 1]))
    args.output.write_text(json.dumps(out) + '\n')
    print(len(out), 'requests,', sum(len(r['answer']) for r in out), 'tokens')


class Person:
    """What a session keeps about the person: the deployed list and their last words, in memory only."""

    def __init__(self, resident, rule):
        self.resident, self.rule, self.deployed, self.recent = resident, rule, list(resident.program.live.words), []

    def ask(self, prompt, tokens, stop=()):
        from compiler.copied_guess import CopiedGuess
        from compiler.guesser_list import follow
        began = time.perf_counter()
        words = follow(self.deployed, prompt + self.recent)
        ready = time.perf_counter() - began
        got = self.resident.ask(prompt, tokens, copied=lambda: CopiedGuess(prompt), rule=self.rule, words=words, stop=stop)
        text = got.text[:tokens + 1]
        ends = [i for i, token in enumerate(text) if token in stop]
        text = text[:ends[0] + 1] if ends else text
        self.recent = list(dict.fromkeys(text[::-1] + prompt[::-1] + self.recent))[:RECENT]
        return text, dict(prompt=len(prompt), kept=got.kept, made=len(got.text) - 1, steps=len(got.kinds), cycles=sum(got.step_cycles), slowest=max(got.step_cycles, default=0),
                          prompt_cycles=got.prompt_cycles, first_ms=1000 * (ready + got.first_seconds), list_ms=1000 * (ready + got.list_seconds))


class Session:
    def __init__(self, args):
        from compiler.copied_guess import StepRule
        from compiler.f2_card import Card, PciWindows
        from compiler.guesser_list import ListRows
        from compiler.resident import Resident
        with open(args.program, 'rb') as file:     # our own file: never load one from elsewhere
            work = pickle.load(file)
        rows = ListRows.load(args.rows, args.checkpoint).prepare() if args.rows else None
        self.windows = PciWindows(args.card)
        try:
            card = Card(self.windows)
            if card.version < work['version']:
                raise SystemExit(f"the image has interface {card.version}, this program needs {work['version']}")
            began = time.perf_counter()
            self.resident = Resident(card, work['program'], rows)
            self.load_seconds = time.perf_counter() - began
        except BaseException:
            self.windows.close()
            raise
        self.card, self.loads = card, 1
        self.rule = StepRule.load(args.rule, work['program'].live.lead) if args.rule else None
        gc.collect()
        gc.freeze()
        gc.disable()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.card.close()
        finally:
            self.windows.close()

    def person(self):
        return Person(self.resident, self.rule)


def rate(rows):
    from compiler.f2_card import CLOCK_HZ
    return sum(r['made'] for r in rows) * CLOCK_HZ / max(sum(r['cycles'] for r in rows), 1)


def day(args):
    requests, done = json.loads(args.answers.read_text()), []
    with Session(args) as session:
        for repeat in range(args.repeat):
            people = {}
            for request in requests:
                person = people.setdefault(request['person'], session.person())
                text, row = person.ask(request['ids'], len(request['answer']) - 1)
                if text != request['answer']:
                    raise SystemExit(f"FAIL: {request['name']}: the text differs from the reference")
                done.append(dict(row, name=request['name'], person=request['person'], kind=request['kind'], repeat=repeat))
        load = session.load_seconds
    args.output.write_text(json.dumps(dict(load_seconds=load, runs=done)) + '\n')
    first = [r['first_ms'] for r in done]
    print(f"PASS: {len(done)} requests, {sum(r['made'] for r in done)} tokens, one load of {load:.1f} s; {rate(done):.1f} tokens/s; "
          f"first token {statistics.median(first):.0f} ms (median), {max(first):.0f} at most; list {statistics.median(r['list_ms'] for r in done):.1f} ms")


def talks(args):
    """Every chat twice: keeping the conversation in the cache, and reading it all again at every turn. The texts must be the same."""
    chats, done, texts = json.loads(args.talks.read_text()), [], {}
    with Session(args) as session:
        for repeat in range(args.repeat):
            for chat in chats:
                for arm in ('kept', 'again') if repeat % 2 == 0 else ('again', 'kept'):
                    person, history, spans = session.person(), [], []
                    session.resident.forget()
                    for turn, words in enumerate(chat['turns']):
                        if arm == 'again':
                            session.resident.forget()
                        prompt = history + words
                        text, row = person.ask(prompt, chat['tokens'], STOP)
                        spans.append((len(prompt), len(prompt) + len(text)))
                        history = prompt + text
                        done.append(dict(row, name=chat['name'], turn=turn, arm=arm, repeat=repeat))
                    if texts.setdefault(chat['name'], dict(prompt=history, spans=spans)) != dict(prompt=history, spans=spans):
                        raise SystemExit(f"FAIL: {chat['name']}, {arm}: the text differs from the first run")
        load = session.load_seconds
    args.output.write_text(json.dumps(dict(load_seconds=load, runs=done, texts=texts)) + '\n')
    args.output.with_suffix('.texts.json').write_text(json.dumps(texts) + '\n')
    for arm in ('kept', 'again'):
        later = [r for r in done if r['arm'] == arm and r['turn']]
        print(f"ALL RUNS AGREE, not yet checked against the reference: {arm}, {len(later)} later turns, {rate(later):.1f} tokens/s, first token {statistics.median(r['first_ms'] for r in later):.0f} ms (median), "
              f"{max(r['first_ms'] for r in later):.0f} at most; {statistics.median(r['prompt'] - r['kept'] for r in later):.0f} of {statistics.median(r['prompt'] for r in later):.0f} prompt tokens read")


def check(args):
    """Every answer token must be what the exact reference picks after the token before it."""
    wrong = missing = tokens = 0
    for name, text in json.loads(args.output.read_text())['texts'].items():
        path = args.refs / f'{name}.npz'
        if not path.exists():
            missing += 1
            continue
        data = np.load(path)
        if data['prompt'].tolist() != text['prompt']:
            raise SystemExit(f'{name}: the reference is of another text')
        for first, stop in text['spans']:
            wrong += int((data['picked'][first - 1:stop - 1] != np.array(text['prompt'][first:stop])).sum())
            tokens += stop - first
    print(f'{tokens} answer tokens checked, {wrong} wrong; {missing} chats without a reference yet')
    raise SystemExit(bool(wrong or missing))


def turn_text(words, first):
    """A turn as Qwen3's template writes it without thinking. The empty thought stays in the history, where the template drops it, so the cache stays valid."""
    return ('' if first else '\n') + f'<|im_start|>user\n{words}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def chat(args):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.checkpoint / 'tokenizer.json'))
    from compiler.f2_card import CLOCK_HZ
    with Session(args) as session:
        person, history = session.person(), []
        print(f'Ready: loaded in {session.load_seconds:.1f} s. /new starts another conversation, /quit ends.')
        while True:
            try:
                words = input('\nyou> ').strip()
            except EOFError:
                break
            if words == '/quit':
                break
            if words == '/new':
                history = []
                continue
            if not words:
                continue
            prompt = history + tokenizer.encode(turn_text(words, not history), add_special_tokens=False).ids
            room = session.resident.program.live.capacity - 2 - len(prompt)
            if room < 16:
                print('This conversation is full. /new starts another.')
                continue
            text, row = person.ask(prompt, min(args.tokens, room), STOP)
            history = prompt + text
            if text[-1] != STOP[0]:                # cut off: close the turn
                history = history + [STOP[0]]
            print('\n' + tokenizer.decode([t for t in text if t not in STOP]))
            speed = row['made'] * CLOCK_HZ / row['cycles'] if row['cycles'] else 0
            print(f"[{speed:.0f} tokens/s, first token {row['first_ms']:.0f} ms, {row['prompt'] - row['kept']} new of {row['prompt']} prompt tokens read]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    first = commands.add_parser('prepare')
    first.add_argument('guesser', type=Path)
    first.add_argument('program', type=Path)
    first.add_argument('--checkpoint', type=Path, required=True)
    first.add_argument('--shifts', type=Path, required=True)
    first.add_argument('--head-basis', type=Path, help='two-stage head (ADR-0024), for a model of width 1,024')
    first.add_argument('--capacity', type=int, default=4096)
    second = commands.add_parser('answers')
    second.add_argument('day', type=Path)
    second.add_argument('refs', type=Path)
    second.add_argument('output', type=Path)
    third = commands.add_parser('check')
    third.add_argument('output', type=Path)
    third.add_argument('refs', type=Path)
    for name in ('day', 'talks', 'chat'):
        one = commands.add_parser(name)
        one.add_argument('program', type=Path)
        if name != 'chat':
            one.add_argument('output', type=Path)
            one.add_argument('--repeat', type=int, default=3)
        one.add_argument('--card', required=True, help='PCI address of the FPGA slot')
        one.add_argument('--checkpoint', type=Path, required=True)
        one.add_argument('--rows', type=Path, required=True)
        one.add_argument('--rule', type=Path)
        if name == 'day':
            one.add_argument('--answers', type=Path, required=True)
        if name == 'talks':
            one.add_argument('--talks', type=Path, required=True)
        if name == 'chat':
            one.add_argument('--tokens', type=int, default=512)
    args = parser.parse_args()
    globals()[args.command](args)


if __name__ == '__main__':
    main()

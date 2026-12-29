"""Try to break the resident program: random chats, texts read while typed and then changed, stops, wrong lists; every answer against the same card without guesses."""
import json, random, sys, time
from pathlib import Path
from types import SimpleNamespace
from compiler.copied_guess import CopiedGuess
from compiler.guesser_list import follow
from tools.f2.resident_run import Session
H = Path('/home/ubuntu'); R = H/'ram/res'; g, rows, seed, seconds = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
args = SimpleNamespace(program=R/g, card='0000:34:00.0', checkpoint=H/'models/Qwen3-0.6B', rows=R/rows, rule=R/'step-rule.json', repeat=1)
people = json.loads((R/'people.json').read_text()); r = random.Random(seed); count = dict(requests=0, tokens=0, reads=0, thrown=0, kept=0, stops=0, longest=0)
with Session(args) as s:
    c, deployed, vocab = s.resident, list(s.resident.program.live.words), 151643
    end, history = time.time() + seconds, []
    while time.time() < end:
        kind = r.random()
        if kind < .35: history = history[:r.randrange(len(history) + 1)]                       # go back to the middle
        if len(history) > 3900 - 130: history = history[:r.randrange(1500, 3600)]
        while len(history) < 1500: history += r.choice(r.choice(r.choice(people)['chats'])['turns'])
        t = r.random(); real = r.choice(r.choice(r.choice(people)['chats'])['turns'])
        new = (real if t < .5 else [r.randrange(vocab) for _ in range(r.randrange(1, 60))] if t < .7 else (real[:7] * 9)[:r.randrange(1, 63)] if t < .85 else [r.choice(real)] * r.randrange(1, 40))
        for _ in range(r.randrange(4)):                                                         # typed, and partly typed otherwise
            part = new[:r.randrange(len(new) + 1)] + [r.randrange(vocab) for _ in range(r.choice((0, 0, 1, 5)))]
            words = r.choice((None, deployed, follow(deployed, part + history), follow(deployed, [r.randrange(vocab) for _ in range(300)])))
            if history + part and c.read(history + part, words): count['reads'] += 1
        prompt, n = history + new, r.randrange(1, 60)
        if r.random() < .15: prompt = (prompt * 3)[:4094 - n]
        stop = (r.choice((13, 11, 198, 220)),) if r.random() < .3 else ()
        got = c.ask(prompt, n, copied=r.choice((None, lambda: CopiedGuess(prompt))), rule=r.choice((None, s.rule)), stop=stop,
                    words=r.choice((None, deployed, follow(deployed, prompt), follow(deployed, [r.randrange(vocab) for _ in range(300)]))))
        count['kept'] += got.kept; count['stops'] += bool(stop); count['requests'] += 1; count['tokens'] += len(got.text); count['longest'] = max(count['longest'], len(prompt))
        if r.random() < .15: c.forget()                                                          # the check reads all of it again, or goes on from what is kept
        truth = c.plain(prompt, len(got.text) - 1)[0] if len(got.text) > 1 else got.text
        if truth != got.text: raise SystemExit(f'FAIL seed {seed} at {count}: {got.text} instead of {truth}')
        history = prompt + got.text[:r.randrange(len(got.text) + 1)]
print('PASS', g, 'seed', seed, count)

"""Where the time of a step goes in a resident program of three lanes, by extra SYNCs between its stages.

  python -m tools.f2.three_trace PROGRAM.run PEOPLE.json OUT.json --card PCI --checkpoint DIR --rows ROWS.npz --rule RULE.json [--count 12]

Each prompt is answered three times: as it is, with SYNCs around the pick of the next token (stages: the layers with the host's work
between two steps, the pick, the guessers), and with SYNCs around the attention of every layer. A SYNC waits for all units, so it also takes away
overlap between the stages: the report has the total of every run beside the undisturbed one. Fails if a token differs.
"""
import argparse
import json
from pathlib import Path
import statistics

from compiler.command_ring import SLOT_BYTES
from compiler.copied_guess import CopiedGuess
from compiler.f2_card import CLOCK_HZ

GEMV, SYNC, ATTEND = 15, 5, 17
STAGES = {'plain': None, 'pick': ('layers', 'pick', 'guessers'), 'attention': ('other', 'attention')}


def cuts(step, stages):
    """Commands before which a SYNC goes."""
    words = [int.from_bytes(step[i:i + 16], 'little') for i in range(0, len(step), SLOT_BYTES)]
    if stages == 'pick':
        matrices = [i for i, word in enumerate(words) if word & 255 == GEMV]
        found, = (k for k, i in enumerate(matrices) if words[i] >> 20 & 1)          # address bit 4: a pick (ADR-0024)
        return [matrices[found - 1], matrices[found] + 1]                           # from the matrix that makes its quick inputs
    return [i + late for i, word in enumerate(words) if word & 255 == ATTEND for late in (0, 1)]


def traced(card):
    """The card, with `card.stages` naming where the steps that follow are cut."""
    extend, card.stages = card._extend, 'plain'

    def _extend(parts, syncs=1, stamp=False):
        if isinstance(parts, tuple) and card.stages != 'plain':                      # a step: where its names look, then its commands
            start, step = parts
            at = [SLOT_BYTES * i for i in cuts(step, card.stages)]
            sync, pieces = step[-SLOT_BYTES:], [step[a:b] for a, b in zip([0, *at], [*at, len(step)])]
            parts, syncs = (start, sync.join(pieces)), 1 + len(at)
        return extend(parts, syncs, stamp)
    card._extend = _extend
    return card


def stages_of(cycles, steps, stages):
    """Cycles of every stage, step by step."""
    each, names = len(cycles) // steps, STAGES[stages] or ('step',)
    if each * steps != len(cycles):
        raise SystemExit('FAIL: the SYNCs do not divide evenly')
    return [{name: sum(cycles[each * i + k] for k in range(each) if k % len(names) == n) for n, name in enumerate(names)} for i in range(steps)]


def trace(resident, prompts, tokens, rule=None, words=None, stop=()):
    rows = []
    for number, prompt in enumerate(prompts):
        text = None
        for stages in STAGES:
            resident.forget()
            resident.card.stages = stages
            got = resident.ask(prompt, tokens, copied=CopiedGuess(prompt), rule=rule, words=words(prompt) if words else None, stop=stop)
            if text not in (None, got.text):
                raise SystemExit(f'FAIL: prompt {number}, {stages}: another text')
            text = got.text
            for (position, kept, *_), cycles in zip(got.kinds, stages_of(got.step_cycles, len(got.kinds), stages)):
                rows.append(dict(prompt=number, stages=stages, position=position, kept=kept, cycles=cycles))
    resident.card.stages = 'plain'
    return rows


def report(rows):
    for stages, names in STAGES.items():
        part = [row['cycles'] for row in rows if row['stages'] == stages]
        total = sum(sum(c.values()) for c in part)
        print(f'{stages:10} {len(part)} steps, median {1000 * statistics.median(sum(c.values()) for c in part) / CLOCK_HZ:.3f} ms',
              *(f'{name} {1000 * statistics.median(c[name] for c in part) / CLOCK_HZ:.3f} ms ({100 * sum(c[name] for c in part) / total:.1f}%)' for name in names or ()))


def main():
    from compiler.guesser_list import follow
    from tools.f2.resident_run import STOP, Session
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('program', type=Path)
    parser.add_argument('people', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--card', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--rule', type=Path)
    parser.add_argument('--count', type=int, default=12, help='first turns used')
    parser.add_argument('--tokens', type=int, default=160)
    args = parser.parse_args()
    prompts = [person['chats'][0]['turns'][0] for person in json.loads(args.people.read_text())[:args.count]]
    with Session(args) as session:
        traced(session.card)
        deployed = list(session.resident.program.live.words)
        rows = trace(session.resident, prompts, args.tokens, session.rule, lambda prompt: follow(deployed, prompt), STOP)
    args.output.write_text(json.dumps(rows))
    report(rows)


if __name__ == '__main__':
    main()

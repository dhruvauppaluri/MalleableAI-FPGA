"""What another word list costs between two requests: choosing it, working out the bytes, writing them to the card.

  python -m tools.f2.list_cost OUT.json PROGRAM.run ROWS.npz LIST.json... --checkpoint DIR (--card PCI | --dry) [--repeat 20]

PROGRAM is a three-lane program of tools/f2/live_run.py with the guesser of ROWS (guesser_export rows). The lists are written one
after the other while the core is stopped, each in place of the one before, and read back page by page as every write
of the driver is. --dry leaves out the card.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle
import statistics
import time

from compiler.guesser_list import ListRows, apply, follow, patch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('program', type=Path)
    parser.add_argument('rows', type=Path)
    parser.add_argument('lists', type=Path, nargs='+')
    parser.add_argument('--checkpoint', type=Path, required=True)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--card')
    where.add_argument('--dry', action='store_true')
    parser.add_argument('--repeat', type=int, default=20)
    args = parser.parse_args()
    with args.program.open('rb') as file:          # our own file: never load one from elsewhere
        program = pickle.load(file)['program']
    image = bytearray(program.memory)              # the host's copy, kept in step with the card's
    program = replace(program, memory=memoryview(image).cast('I'))
    base, rows = list(program.live.words), ListRows.load(args.rows, args.checkpoint).prepare()
    lists = [json.loads(path.read_text()) for path in args.lists]
    card, report = None, dict(where='F2 card' if args.card else 'dry', image_bytes=len(image), changes=[])
    if args.card:
        from compiler.f2_card import Card, PciWindows
        windows = PciWindows(args.card)
        card = Card(windows)
        card.load(program)
        report['load_seconds'] = card.load_seconds
    try:
        for _ in range(args.repeat):
            for words in [*lists, base]:
                clock = [time.perf_counter()]
                follow(base, words[-3000:])
                clock.append(time.perf_counter())
                program_, writes = patch(program, words, rows)
                clock.append(time.perf_counter())
                for address, data in writes if card else ():
                    card._store(address, data)
                clock.append(time.perf_counter())
                apply(image, writes)
                places = sum(a != b for a, b in zip(program.live.words, words))
                program = program_
                report['changes'].append(dict(places=places, bytes=sum(len(d) for _, d in writes), writes=len(writes),
                                              choose_ms=1000 * (clock[1] - clock[0]), patch_ms=1000 * (clock[2] - clock[1]), write_ms=1000 * (clock[3] - clock[2])))
    finally:
        if card:
            card.close()
            windows.close()
    args.output.write_text(json.dumps(report) + '\n')
    for places in sorted({c['places'] for c in report['changes']}):
        same = [c for c in report['changes'] if c['places'] == places]
        print(f"{places} places, {same[0]['bytes'] / 1e6:.2f} MB: " + ', '.join(f"{k} {statistics.median(c[k + '_ms'] for c in same):.2f} ms" for k in ('choose', 'patch', 'write')))


if __name__ == '__main__':
    main()

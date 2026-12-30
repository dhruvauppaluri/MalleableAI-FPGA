"""Every part of a resident program, compiled at every position it can start at, against what the host sends (ADR-0028).

  python -m sim.position_check [--share 0/4]

The compiler emits each part at three positions and the host adds position times slope. Here a model of two layers with the card's
configuration (128 wide heads, all heads in one attend, two-stage head, guessers with a middle layer, 4,096 places) is compiled with
every part at all of its positions.
"""
import argparse

import numpy as np

import compiler.scaled_decoder as scaled
from compiler.decoder import position_template
from sim.resident_check import CONFIG
from tests.test_live_guesses import CASES, workload

CAPACITY = 4096


def main(share, shares):
    prompt, tokens, words, kv_heads = CASES[0]
    spec, weights, guesser = workload(prompt, tokens + 3, 20 * words, kv_heads * 2, middles=(1,), three=True, head_dim=128, n_heads=4, vocab=640, two_stage=True)
    spec['seq'] = CAPACITY
    options = dict(stream_bytes=1024, seq_engine=True, capture_logits=False, pass_inputs=6, sides=3, batched=True, guesser=guesser, joined=True, spans=True)
    host = scaled.compile_scaled_decoder(spec, weights, (0,), CAPACITY - 1, CONFIG, resident=True, **options).live
    # The first position of each part, and how many positions it covers. A step that fills the place before it starts at 1 or later.
    legal = {name: range(0 if name in ('three', 'one', 'last') else 1, CAPACITY - (0 if name in ('one', 'last', 'plain') else 2)) for name in host.templates}
    asked = {name: [2, 3, *places[share::shares]] for name, places in legal.items()}
    most = max(map(len, asked.values()))
    asked = {name: places + [places[-1]] * (most - len(places)) for name, places in asked.items()}      # the compiler wants as many of each
    checked = {name: set() for name in legal}

    def every(positions, parts):
        """In place of position_template: the parts at all the positions, against the host's."""
        name = host_names.pop(0)
        slot, change = host.templates[name]
        for position, part in zip(positions, parts, strict=True):
            made = np.array([(c & 2**64 - 1 & ~0xff00, c >> 64, 0, 0) for c in part], dtype='<u8')
            sent = slot + change * np.uint64(position)
            sent[:, 0] &= ~np.uint64(0xff00)               # the tag, which only names a command in an error
            if not np.array_equal(made, sent):
                raise SystemExit(f'FAIL: {name} at {position}')
            checked[name].add(position)
        return position_template(positions[:2] + positions[-1:], [parts[0], parts[1], parts[-1]])
    host_names = list(host.templates)
    scaled.position_template = every
    scaled.compile_scaled_decoder(spec, weights, (0,), CAPACITY - 1, CONFIG, resident=asked, **options)
    missing = [name for name, places in legal.items() if not checked[name] >= set(places[share::shares])]
    if missing or host_names:
        raise SystemExit(f'FAIL: not checked: {missing} {host_names}')
    print(f'PASS: {sum(len(places[share::shares]) for places in legal.values()):,} parts, share {share} of {shares}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--share', default='0/1')
    main(*map(int, parser.parse_args().share.split('/')))

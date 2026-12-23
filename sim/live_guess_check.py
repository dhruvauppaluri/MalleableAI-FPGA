"""Live guessing (ADR-0023) by the real card driver on the simulated F2 design.

  python -m sim.live_guess_check SIMULATOR CASE [+plusargs]

Cases 4 to 7 add copied guesses to 0 to 3; 8 to 15 are 0 to 7 with the two-stage head (ADR-0024),
which needs PICK=1; 16 to 31 are 0 to 15 with a guesser that also reads an inner layer.

The generated text must be that of plain greedy decoding by the integer reference, every step must
have been right or wrong as the reference guesser says, and the caches must be equal.
"""
import sys

import numpy as np

from compiler.copied_guess import CopiedGuess
from compiler.f2_card import Card
from compiler.scaled_decoder import compile_scaled_decoder
from sim.f2_cosim import SimulatedWindows
from sim.scaled_decoder_fixture import apply_rings
from tests.test_live_guesses import CONFIG, expected_run, workload

CASES = (((20, 21, 3), 12, 24, 2), ((12, 25, 28, 1), 12, 24, 2), ((6, 13), 14, 24, 1), ((9, 8, 30, 2, 17), 12, 24, 1))


def main(simulator, case, *arguments):
    windows = SimulatedWindows(simulator, *(arguments or ('+stall=0',)))
    seen = []
    try:
        with Card(windows, timeout=120) as card:
            for prompt, tokens, words, kv_heads in CASES[int(case) % len(CASES):][:1]:
                copying = int(case) % 8 >= len(CASES)
                two_stage, middles = int(case) % 16 >= 8, (1,) if int(case) >= 16 else ()
                spec, weights, guesser = workload(prompt, tokens + 1, 20 * words if two_stage else words, kv_heads, middles=middles,
                                                  **(dict(vocab=640, two_stage=True) if two_stage else {}))
                text, kinds, model = expected_run(spec, weights, guesser, prompt, tokens, CopiedGuess(prompt) if copying else None)
                program = compile_scaled_decoder(spec, weights, list(prompt), tokens + 1, CONFIG, stream_bytes=1024, seq_engine=True,
                                                 capture_logits=False, pass_inputs=4, sides=2, batched=True, telemetry=True, guesser=guesser)
                got, took, cycles = card.generate(program, tokens, copied=CopiedGuess(prompt) if copying else None)
                if took != kinds or got[:len(text)] != text:
                    raise SystemExit(f'FAIL: {got} by {took}, expected {text} by {kinds}')
                filled = len(prompt) + tokens
                # One position more has room, which only a guess can have written.
                def layout(rows_of):
                    cache = [[np.concatenate((rows_of(np.asarray(part)), np.zeros_like(np.asarray(part)[:1]))) for part in layer]
                             for layer in model.cache]
                    return apply_rings(({}, model.windows, cache), program.observations, spec)
                caches, used = layout(lambda part: part), layout(np.ones_like)
                checked = 0
                for name, wanted in caches.items():
                    start, count = program.observations[name]
                    data = np.frombuffer(windows.memory_read(4 * start, 4 * count), '<u4')
                    mask = np.array(used[name]) != 0
                    checked += int(mask.sum())
                    if not np.array_equal(data[mask], np.array(wanted, dtype=np.uint32)[mask]):
                        raise SystemExit(f'FAIL: {name} differs')
                seen += [right for _, right, _ in kinds]
                print(f'PASS: live guessing{", two-stage head" * two_stage}{", inner layer" * bool(middles)}, prompt {len(prompt)}, {tokens} tokens in {len(kinds)} steps, {sum(r for _, r, _ in kinds)} guesses '
                      f'right, {sum(c for *_, c in kinds)} copied, {filled} cache entries, {checked} words; steps {sorted(cycles[program.prefill_syncs:])[len(kinds)//2]} cycles', flush=True)
    finally:
        code = windows.close()
    if code:
        raise SystemExit(f'simulation exit {code}')
    if not any(seen) or all(seen):
        raise SystemExit('FAIL: the cases need right and wrong guesses')


if __name__ == '__main__':
    main(*sys.argv[1:])

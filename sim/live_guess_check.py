"""Live guessing (ADR-0023) by the real card driver on the simulated F2 design.

  python -m sim.live_guess_check SIMULATOR CASE [+plusargs]

Cases 4 to 7 add copied guesses to 0 to 3; 8 to 15 are 0 to 7 with the two-stage head (ADR-0024),
which needs PICK=1; 16 to 31 are 0 to 15 with a guesser that also reads an inner layer. 32 to 63 are
0 to 31 with joined passes and one attend for all heads (ADR-0025) of 128 words, which needs HEAD_DIM=128.
64 to 127 are 0 to 63 with three lanes and a second guesser (ADR-0027), which needs SIDES=3.

The generated text must be that of plain greedy decoding by the integer reference, every step must
have been right or wrong as the reference guesser says, and the caches must be equal.
"""
import sys

import numpy as np

from compiler.copied_guess import KEPT_LONGEST, CopiedGuess, CopyMemory, KeptCopies
from compiler.f2_card import Card
from compiler.scaled_decoder import compile_scaled_decoder
from sim.f2_cosim import SimulatedWindows
from sim.scaled_decoder_fixture import apply_rings
from tests.test_live_guesses import CASES, CONFIG, expected_run, expected_three, random_rule, workload



def primed(prompt, answer):
    """A copy memory taught by one request: the prompt and its answer through a CopiedGuess."""
    memory = CopyMemory()
    copied = CopiedGuess(prompt, memory=memory, longest=KEPT_LONGEST)
    for token in answer:
        copied.add(token)
    return memory


def main(simulator, case, *arguments):
    windows = SimulatedWindows(simulator, *(arguments or ('+stall=0',)))
    seen = []
    try:
        with Card(windows, timeout=120) as card:
            for prompt, tokens, words, kv_heads in CASES[int(case) % len(CASES):][:1]:
                copying = int(case) % 8 >= len(CASES)
                two_stage, middles = int(case) % 16 >= 8, (1,) if int(case) % 32 >= 16 else ()
                spans, three = int(case) % 64 >= 32, int(case) >= 64
                kv_heads *= 1 + spans
                spec, weights, guesser = workload(prompt, tokens + (3 if three else 1), 20 * words if two_stage else words, kv_heads, middles=middles, three=three, **(dict(head_dim=128, n_heads=4) if spans else {}),
                                                  **(dict(vocab=640, two_stage=True) if two_stage else {}))
                copied = CopiedGuess(prompt) if copying else None
                if three:
                    text, kinds, model, places = expected_three(spec, weights, guesser, prompt, tokens, copied)
                else:
                    text, kinds, model = expected_run(spec, weights, guesser, prompt, tokens, copied)
                program = compile_scaled_decoder(spec, weights, list(prompt), tokens + (3 if three else 1), CONFIG, stream_bytes=1024, seq_engine=True,
                                                 capture_logits=False, pass_inputs=6 if three else 4, sides=3 if three else 2, batched=True, telemetry=True, guesser=guesser,
                                                 joined=spans, spans=spans)
                got, took, cycles = card.generate(program, tokens, copied=CopiedGuess(prompt) if copying else None)
                both = min(len(got), len(text))    # the last step may go past the wanted tokens
                if took != kinds or got[:both] != text[:both] or both <= tokens:
                    raise SystemExit(f'FAIL: {got} by {took}, expected {text} by {kinds}')
                filled = len(prompt) + tokens
                if three:                          # cache places hold positions in the order the steps left them
                    filled = len(places)
                # One position more has room, which only a guess can have written.
                def placed(rows):
                    if not three:
                        return np.concatenate((rows, np.zeros_like(rows[:1])))
                    out = np.zeros((len(prompt) + tokens + 3, *rows.shape[1:]), rows.dtype)
                    for place, position in enumerate(places):
                        if position is not None:
                            out[place] = rows[position]
                    return out

                def layout(rows_of):
                    cache = [[placed(rows_of(np.asarray(part))) for part in layer]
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
                kept_note = ''
                if three and copying:              # a kept memory taught by the first answer: the same steps from the model
                    again, took_again, _ = card.generate(program, tokens, copied=KeptCopies(prompt, primed(prompt, got), needed=0.0))
                    wanted, kinds_again, _, _ = expected_three(spec, weights, guesser, prompt, tokens, KeptCopies(prompt, primed(prompt, got), needed=0.0))
                    both = min(len(again), len(wanted))
                    if took_again != kinds_again or again[:both] != wanted[:both] or both <= tokens:
                        raise SystemExit(f'FAIL: kept copies gave {again} by {took_again}, expected {wanted} by {kinds_again}')
                    kept_note = f', kept copies from the first answer: same text and steps ({len(kinds_again)})'
                if three:                          # steps chosen by a table: any table gives the same text
                    rule = random_rule(guesser, int(case))
                    again, took_again, _ = card.generate(program, tokens, copied=CopiedGuess(prompt), rule=rule)
                    wanted, kinds_again, _, _ = expected_three(spec, weights, guesser, prompt, tokens, CopiedGuess(prompt), rule)
                    both = min(len(again), len(text))
                    if took_again != kinds_again or again[:both] != text[:both] or both <= tokens:
                        raise SystemExit(f'FAIL: a random rule gave {again} by {took_again}, expected {text} by {kinds_again}')
                    kept_note += f', a random rule: same text in {len(kinds_again)} steps'
                if three:
                    seen += [kept > 1 for _, kept, *_ in kinds]
                    late = sum(b is not None and a is not None and b < a for a, b in zip(places, places[1:]))
                    print(f'PASS: three lanes{", two-stage head" * two_stage}{", inner layer" * bool(middles)}{", heads in one attend" * spans}, prompt {len(prompt)}, {len(got) - 1} tokens in {len(kinds)} steps, '
                          f'kept {[k[1] for k in kinds]}, {sum(k[2] == "fork" for k in kinds)} forks, {late} places filled late, {sum("copy" in k[3:] for k in kinds)} copied, {checked} cache words; '
                          f'steps {sorted(cycles[program.prefill_syncs:])[len(kinds)//2]} cycles{kept_note}', flush=True)
                    continue
                seen += [right for _, right, _ in kinds]
                print(f'PASS: live guessing{", two-stage head" * two_stage}{", inner layer" * bool(middles)}{", heads in one attend" * spans}, prompt {len(prompt)}, {tokens} tokens in {len(kinds)} steps, {sum(r for _, r, _ in kinds)} guesses '
                      f'right, {sum(c for *_, c in kinds)} copied, {filled} cache entries, {checked} words; steps {sorted(cycles[program.prefill_syncs:])[len(kinds)//2]} cycles', flush=True)
    finally:
        code = windows.close()
    if code:
        raise SystemExit(f'simulation exit {code}')
    if not three and (not any(seen) or all(seen)):   # tests/test_live_guesses.py checks it for three lanes
        raise SystemExit('FAIL: the cases need right and wrong guesses')


if __name__ == '__main__':
    main(*sys.argv[1:])

# Two lanes with the guesser on the card, 2026-12-24

Qwen3-0.6B on the F2 card, one chip image, 250 MHz. The accelerator guesses its own next token
([ADR-0023](../../../adr/0023-guesser-on-the-chip.md)) and a second position lane
([ADR-0021](../../../adr/0021-second-position-lane.md)) checks the guess in the same step. Everything is
measured on the card's clock, from the last prompt token's result to the last generated token's, so the
host's work between steps is included. Three runs each, 160 generated tokens a text, the
median run in the tables; runs of one text differ by at most 0.25%.

**Eight real texts: 485.3 tokens/s, from 248.2 on the one-lane image
([kv8-20261223](../kv8-20261223/README.md)), 1.96 times.** Every generated token equals the integer
reference, which decodes greedily without guesses. The guesses are live: the chip computes them during the run.

| Text | Prompt tokens | One-lane image | Guesser and copies | | Guesser alone |
|---|---:|---:|---:|---:|---:|
| open question | 16 | 258.7 | 450.5 | 1.74x | 454.5 |
| new code | 23 | 257.9 | 490.1 | 1.90x | 499.7 |
| story | 23 | 257.9 | 466.5 | 1.81x | 479.9 |
| code edit | 100 | 249.4 | 490.8 | 1.97x | 500.3 |
| code explanation | 133 | 245.3 | 512.2 | 2.09x | 482.5 |
| summary | 151 | 243.4 | 456.4 | 1.88x | 470.0 |
| to JSON | 170 | 241.3 | 535.0 | 2.22x | 540.2 |
| correction | 243 | 233.9 | 492.6 | 2.11x | 423.6 |
| All, tokens over time | | 248.2 | **485.3** | 1.96x | 479.1 |

"Copies" also takes a guess from the prompt when the last words occur there (`compiler/copied_guess.py`). It
helps two texts and costs a little on the other six. With it 794 steps give 1,284 tokens (1.62 a step) and 490 guesses are
right; without it 811 steps and 474.

## Where the gain comes from

The same image and the same eight texts, one feature after the other (`ablation/`):

| Program | Tokens/s | Against the row above |
|---|---:|---:|
| One position a step, commands of the one-lane image | 246.2 | |
| and batched commands ([ADR-0022](../../../adr/0022-batched-vector-commands.md)) | 279.0 | 1.13x |
| and the two-stage head ([ADR-0024](../../../adr/0024-two-stage-head.md)) | 325.8 | 1.17x |
| and the second lane with the guesser | **479.1** | **1.47x** |
| and copied guesses | 485.3 | 1.01x |

Guesser and second lane with the full head: 409.4, 1.47 times the second row. Rows without a guesser have no host work
between steps, so the comparison leans against the guesser. The first three rows also compare every
cache word: 293,159,226 words, all equal. Rows with a guesser compare the tokens.

A step for two positions, with the check and the next guess, takes 2.97 ms and 0.0018 ms for every
past token; a step for one position without a guess takes 2.73 ms and the same 0.0018 ms (least squares
over the eight texts). So a guess costs 9% more time a step and gives 1.58 tokens instead of one.

The first row is 0.8% below the one-lane image with the same programs (246.2 against 248.2): the price of the register stages
that the second lane needed to meet timing.

## Other kinds of text

None of the eight prompts above is in the guesser's training texts, but those come from the same eight kinds of
task with the same wording of the request. So ten prompts of other kinds were written before any of them was run
(`tools/f2/prompts/other_kinds.json`), and all ten are reported. Same image and guesser, 160 tokens, three runs, tokens/s:

| Text | No guess | Guesser alone | Right | | With copies | |
|---|---:|---:|---:|---:|---:|---:|
| maths | 333.9 | 464.5 | 50% | 1.39x | 448.0 | 1.34x |
| translation | 330.1 | 355.2 | 17% | 1.08x | 422.3 | 1.28x |
| letter | 338.1 | 449.8 | 44% | 1.33x | 450.2 | 1.33x |
| SQL | 333.0 | 405.7 | 32% | 1.22x | 416.4 | 1.25x |
| chat, two turns | 332.4 | 407.1 | 32% | 1.22x | 403.8 | 1.21x |
| puzzle | 334.2 | 415.2 | 34% | 1.24x | 418.1 | 1.25x |
| Rust | 337.1 | 398.2 | 28% | 1.18x | 405.2 | 1.20x |
| German | 335.4 | 321.9 | 4% | 0.96x | 362.3 | 1.08x |
| arguments | 337.6 | 389.6 | 25% | 1.15x | 405.9 | 1.20x |
| timetable | 334.1 | 414.0 | 34% | 1.24x | 430.1 | 1.29x |
| All, tokens over time | 334.6 | 398.1 | 29% | **1.19x** | 414.8 | **1.24x** |

**The gain is 1.19 times here, not 1.47.** The guesser was trained on English requests of eight kinds and on Python source. In German it
is nearly always wrong and the decode is 4% slower than without it. Its weights are data, so a better one needs no new image.

The two-stage head changes a token in two of the ten texts: once in the translation and eight times in the German text,
9 of 1,600 positions along the reference texts. Its basis was fitted to English text and code. Those two texts were run against a reference that applies the
same rule (`text_run.py reference --head-basis`). The translation and the timetable end after 79 and 91 tokens; the
runs go on to 160 like the others.

## Quality

The guesser does not change the output. The number format does: the byte cache and single weight image pick the
same next token as the floating-point model for 94.01% of the test positions, against 96.75% for the first
design ([measured earlier](../kv8-20261223/README.md)). The two-stage head may pick another token than the full
one; on the first eight texts it never does, on the ten others 9 times, and `tools/f2/live_run.py prepare` refuses a text where it would.

## Build

Source da90534, `SIDES=2 BATCHED=1 PICK=1 KV8=1 INPUTS=4`, interface version 5. After routing in AWS's
shell the worst setup slack is +0.009 ns and hold +0.010 ns, no failing path. The regression of that source passes, 279 checks.
[Handoff 41](../../handoffs/41-early-timing.md) tells how it got there.

## Not measured

- Energy or board power.
- Prompt tokens: they run in pairs without guesses, about 1.4 ms a token.
- The guesser saw one training seed.

## Files

`live/TEXT.json` with copied guesses, `live/TEXT-nocopy.json` without, `ablation/TEXT-one-lane.json`, `-b1` (batched commands),
`-p1` (two-stage head too) and `-p4` (guesser with the full head). Each holds the cycles of every step.
`other-kinds/` has the ten other texts with the same endings.

## Where the time of a step goes

`stages/`, from `tools/f2/step_trace.py`, with copies on: one run as it is and one with two extra SYNCs a step. Both runs
give the reference text and the same guesses. Medians in ms at 250 MHz:

| Text | Whole step | Layers and host | Pick the token | Guesser |
|---|---:|---:|---:|---:|
| Story | 3.187 | 2.924 | 0.206 | 0.069 |
| New code | 3.175 | 2.936 | 0.193 | 0.069 |
| Maths | 3.247 | 2.993 | 0.181 | 0.069 |
| German | 3.243 | 2.964 | 0.200 | 0.069 |

The guesser's own commands take about 2% of a step. The rest of the 9% that a step with a guess costs (see above) is the
second position in the layers and the head, and the host's choice of the next step.

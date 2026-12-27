# ADR-0027: Three lanes and a second guesser

Status: on the card since 2026-12-26, interface 7, 250 MHz ([evidence](../v2/evidence/three-lanes-20261226/README.md)).

Live guessing (ADR-0023) runs a step at two positions: the token just picked, and a guess of the next one. A step gives
one token, or two if the guess was right. A third lane can give a third token, or save a step whose guess was wrong.

## What the third lane carries

- **Chain**: positions p, p+1 and p+2. Lane C holds a guess of the token *after* the guess, from a second network.
- **Fork**: positions p, p+1 and p+1. Lanes B and C hold two candidates for the same place: the guess and the runner-up.

With p the chance of the guess, q that of the guess after it and r that of the runner-up, a chain gains p(1+q) and a fork
p+r. The card has scores, not chances. A step is a chain when the best score leads the second by ln 2, which takes q as one
half. On held-out texts that rule gave 16% more tokens a step than two lanes, against 7% for forks alone and 13 to 14% for
chains alone (`optimizer/serving/third_lane.py`). The factor between integer scores and logarithms is in the exported file.

A guess copied from the text comes first where copies have been right more often: B and C hold the two tokens that
followed last time. Else the copy is the other candidate of a fork. `compiler/copied_guess.py` has the rule (`plan`).

## The second guesser

The same shape as the first, with one more input: x = N(A h + C m + B e + P z), y = x + D(silu(G x) * U x). h and m are the
model's states at the picked token, as for the first guesser. e is the embedding of the *guess*, and z the first guesser's
last normalized vector. The arithmetic is that of ADR-0023 (`compiler/guesser.py`, `guess_two`). Every lane runs both
networks for its own position, so the next step can start from any lane.

## Hardware (interface 7)

`SIDES=3` adds a vector side C with its own attention unit and scratch memory. `INPUTS=6` gives the weight engine six
vectors a pass, two for each lane.

- `LANE_MODE` has three bits: 4 is side C alone, 5 a chain and 6 a fork. In both, the three sides work in step. In mode 0
  everything written goes to all sides.
- An attend of three queries reads the cache once. In a chain A leaves out the last two entries and B the last. In a fork A
  leaves out the last two, B the last, and C the one before it.
- A weight pass over six inputs has to merge pairs (ADR-0022); three inputs need no merging. Activations of the
  three sides load at the same time.
- `ARGMAX` with bit 106 writes three words for each side, nine in all, to every side: the best index, the second, and the
  difference of their values, saturated. Equal values go to the first index.

Side C's scratch memory is block RAM. In UltraRAM, sides B and C would fill all 320 of one die.

## A rejected guess before a kept one

A fork won by C leaves B's rejected entry at p+1 in the cache and C's at p+2, whose position is also p+1. Nothing is copied.
Attention does not depend on the order of entries, so the next step writes its first entry into the free place and is
complete again. Each position therefore has four step programs: chain or fork, with or without such a place.
The rotary angle belongs to the position, not to the place.

## Host

The host reads 21 words after a step: each lane's token, guess, runner-up and lead, and second guess. It then sends one of
15 starts (three lanes to go on from, five pairs of sources) and the step program. A start only fetches three embeddings. Two spare
records of the guess table hold copied guesses.

## Tests

`make test-f2-three` runs the card's driver against the simulated design: chains, forks, kept 1, 2 and 3 tokens, places
filled late, copies, stalls, aborted runs and failing HBM ports. Text, steps and every cache word equal the reference.

## Simulated cost of a step

Matrices of the real width, almost no past tokens, no memory stalls:

| | Two lanes | Three lanes |
|---|---:|---:|
| Each decoder layer | 21,213 cycles | 21,239 |
| Head, guessers and the rest | 22,581 | 41,305 |

For 28 layers that is about 3% more cycles a step. Qwen3-0.6B itself (28 layers, prompt of 4 tokens, older second guesser)
gave the reference's 13 tokens in the prompt and 7 steps, each with the outcome that the reference predicts, at 709,574 to 725,763
cycles a step.

## On the card

A step takes 3.15 ms in the median over 42 texts, against 3.00 with two lanes, and gives 1.82 tokens on new prompts and 2.15 on the
usual ones, from 1.54 and 1.66. Eight usual texts: 667.5 tokens/s, from 540.8. Twelve new prompts: 578.0, from 514.2. Every token equals the
reference. The estimate in software was 615 to 645 for the usual texts.

The chip uses 401,297 LUTs and 6,766 of 9,024 DSPs. Timing is met with 0.000 ns to spare, so another lane needs a different layout.

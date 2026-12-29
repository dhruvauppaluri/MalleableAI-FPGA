# Guessers that follow the person: the card run (2026-12-28 to 29)

Same chip image as [three lanes](../three-lanes-20261226/README.md) (interface 7, 250 MHz). Only data in the card's memory and the host program change. Rules set before the runs:
[manifest](../../workload-guessers/MANIFEST.md). How it was found, with what failed: [log](../../workload-guessers/LOG.md), E8 to E16.

**What changed.** (1) Both guessers are trained on more realistic requests, same size. (2) The list of 8,192 words they can name follows the prompt and the person's last 3,000 words; it is changed in the card's memory between requests.
(3) A small table on the host chooses in every step whether to look two words ahead or to hold a second candidate.

| Tokens/s | Before | (1), and (2) for people | **All three** |
|---|---:|---:|---:|
| Six simulated people, 72 requests in order, 34 changes of subject | 538.9 | 562.1 | **565.8, +5.0% [+4.0, +6.0]** |
| of these, right after a change of subject | 542.9 | 563.6 | **568.2, +4.7% [+3.0, +6.3]** |
| 24 single requests of 24 people | 523.2 | 545.3, +4.2% [+2.7, +5.7] | |
| 42 usual texts, list not changed | 596.3 | 601.5, +0.9% [0.0, +1.8] | **605.6, +1.6% [+0.5, +2.6]** |

Tokens over decoding time, bootstrap intervals over requests. The earlier four groups of the 42 texts, as the harmonic mean over texts:

| | Published | Before, again | (1) | (1) and (3) |
|---|---:|---:|---:|---:|
| Eight usual texts | 667.5 | 667.1 | 664.5 | 666.9 |
| Ten other kinds | 587.8 | 587.9 | 598.0 | 604.3 |
| Twelve prompts fixed before the broad training | 580.2 | 580.2 | 587.2 | 594.2 |
| Twelve new prompts | 578.0 | 577.9 | 581.3 | 581.9 |

- The gain comes from following a person. On the old single texts, without the list, there is little or none.
- Not everything gains: German +0.8% in the sessions; Japanese and physics −4.2% on the 42 texts.
- Every token of the 66 texts equals the integer reference while running. The 72 requests and the long texts were run first and [compared afterwards](../../../../tools/f2/check_texts.py): 81 texts, 10,986 tokens, all equal (each long text counts twice, with and without copied guesses).
- Changing the list between two requests: 116 places and 1.0 MB (medians), 0.75 ms to choose, 2.6 ms to work out the bytes, 1.4 ms to write and read back, 4.7 ms in all (6.4 at most).

## Context length

Table and explanation: log, E13. 567 tokens/s with 128 tokens of context, 387 with 1,024, 315 with 2,048, 219 with 3,072, 182 with 4,029; first token after 0.11, 1.13, 2.89, 5.28 and 8.13 s. A step takes 716,000 cycles plus 449 for every past
token: the bytes of the past at 128 a cycle, the width of the path into the attention unit. The limit is 4,096 tokens, the size of a memory on the chip.

## Stress tests

| | Runs | Tokens | Wrong |
|---|---:|---:|---:|
| Attacks on the list: answer's words removed, random bytes, 60 changes in a row, cut off halfway (log, E15) | 624 | 87,431 | 0 |
| All guesses right, all wrong, random, normal, about a minute each | 165 | 21,195 | 0 |
| Eight minutes normal, eight minutes with random guesses | 735 | 95,495 | 0 |
| **All** | **1,524** | **204,121** | **0** |

271 MB of the guessers' memory read back equal. The slowest step of the 16 minutes took 3.88 ms.

**Power.** The card's own meter showed 22 to 27 W on the FPGA's core supply (Vccint) during the long run, with two readings of 35 W, and 21 W right after it. Memory, the other supplies and the host are not in this, so it is not the energy of a token.

## Limits

- The people are simulated, and their requests are development data on which the guessers were chosen. The table of steps was made from the same 24 people; its clean tests are the 42 texts here and the eight workloads of E12.
- Every request still loads a whole program of about 1.2 GB (2.6 s), which is not in these numbers. Before this can serve a person, the program must stay on the card between requests.

## Files

`runs/card`: 66 texts, before and (1)/(2). `runs/last`: 42 texts with the table. `runs/day`: the sessions, `day.json` their plan. `runs/ctx`: context lengths. `runs/stress`. `step-rule.json`: the table.
Speeds: `python -m tools.f2.users_table runs/card user` (or `-user`), `python -m tools.f2.day_table runs/day/*.json`.

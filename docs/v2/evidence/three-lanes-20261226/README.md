# Three lanes and a second guesser, on the card, 2026-12-26

Qwen3-0.6B on the F2 card, 250 MHz, three position lanes and two guessers, interface 7
([ADR-0027](../../../adr/0027-three-lanes.md)). New against [heads-together-20261226](../heads-together-20261226/README.md):
a third lane, and a second network that guesses the token after the guess. The first guesser is unchanged. The time runs from the
last prompt token's result to the last generated token's and includes the host's work between steps. 160 generated tokens a text,
three runs, median run of each text, tokens over time in the groups.

**Eight usual texts: 667.5 tokens/s, from 540.8 with two lanes. Twelve new prompts: 578.0, from 514.2.** Every generated token of
every run equals the integer reference.

| Texts | No guesses | Two lanes | Three lanes | Against two | Against no guesses | Three lanes, no copies |
|---|---:|---:|---:|---:|---:|---:|
| Eight usual texts | 348.0 | 540.8 | **667.5** | 1.23x | 1.92x | 616.5 |
| Ten other kinds | 358.8 | 515.8 | **587.8** | 1.14x | 1.64x | 557.0 |
| Twelve prompts fixed before the broad training | 358.5 | 512.6 | **580.2** | 1.13x | 1.62x | 563.5 |
| Twelve new prompts | 357.8 | 514.2 | **578.0** | 1.12x | 1.62x | 539.6 |

"No guesses" and "two lanes" are from the image with two lanes. The twelve new prompts were used neither to train nor to choose
anything.

- A step takes 3.15 ms (median), 99% take at most 3.50 ms, the longest took 3.68 ms. With two lanes: 3.00, 3.34 and 3.53 ms.
- Of 3,582 steps, 2,696 were chains (996 kept three tokens, 758 two, 942 one) and 886 forks (412 kept two tokens).
- First token of a 56-token prompt: 50 ms, from 69 ms. A prompt runs three tokens at a time.
- The gain over no guesses ranges from 1.36 (german) to 2.47 times (to-json, 830 tokens/s).

## Chip

Timing is met at 4 ns with nothing to spare: setup 0.000 ns, hold +0.001 ns, no failing path, all 1,238,308 nets routed.
401,297 LUTs (30.8%), 571,166 registers (21.9%), 6,766 DSPs (75.0%), 414 UltraRAMs (43.1%), 644 block RAMs (31.9%). The image with two
lanes has 286,468 LUTs, 383,680 registers, 4,520 DSPs, 334 UltraRAMs and 315.5 block RAMs.

## Every text

| Text | Prompt tokens | No guesses | Two lanes | Three lanes | Gain over no guesses | Tokens a step | Three lanes, no copies |
|---|---:|---:|---:|---:|---:|---:|---:|
| story | 23 | 366.0 | 506.9 | 624.1 | 1.71x | 1.93 | 638.1 |
| code-edit | 100 | 349.7 | 540.1 | 651.3 | 1.86x | 2.10 | 620.0 |
| open-question | 16 | 368.1 | 517.2 | 555.2 | 1.51x | 1.70 | 566.9 |
| new-code | 23 | 367.1 | 578.1 | 700.5 | 1.91x | 2.16 | 708.4 |
| code-explain | 133 | 342.2 | 555.6 | 685.8 | 2.00x | 2.25 | 613.5 |
| summarise | 151 | 339.2 | 515.6 | 666.6 | 1.97x | 2.21 | 593.7 |
| to-json | 170 | 336.3 | 615.9 | 830.2 | 2.47x | 2.75 | 840.8 |
| correct | 243 | 321.3 | 515.1 | 685.5 | 2.13x | 2.39 | 472.0 |
| maths | 68 | 358.6 | 599.9 | 727.3 | 2.03x | 2.27 | 736.0 |
| translate | 75 | 355.1 | 529.3 | 637.6 | 1.80x | 2.01 | 483.5 |
| letter | 43 | 362.4 | 572.3 | 676.1 | 1.87x | 2.10 | 692.8 |
| sql | 67 | 356.9 | 534.9 | 614.1 | 1.72x | 1.94 | 597.7 |
| chat | 72 | 356.9 | 498.3 | 559.6 | 1.57x | 1.76 | 571.5 |
| puzzle | 59 | 357.9 | 479.0 | 545.7 | 1.52x | 1.73 | 542.9 |
| rust | 43 | 360.9 | 511.9 | 566.5 | 1.57x | 1.78 | 560.3 |
| german | 56 | 359.7 | 448.4 | 488.9 | 1.36x | 1.52 | 427.0 |
| debate | 42 | 362.0 | 502.5 | 565.3 | 1.56x | 1.76 | 529.1 |
| timetable | 56 | 358.0 | 512.5 | 566.4 | 1.58x | 1.79 | 553.9 |
| physics | 66 | 358.8 | 579.6 | 732.0 | 2.04x | 2.29 | 740.6 |
| cplusplus | 48 | 360.4 | 497.4 | 516.7 | 1.43x | 1.62 | 522.2 |
| minutes | 66 | 356.4 | 499.5 | 552.3 | 1.55x | 1.76 | 558.1 |
| italian | 53 | 359.7 | 502.1 | 585.4 | 1.63x | 1.83 | 500.7 |
| chat3 | 115 | 347.1 | 499.5 | 621.0 | 1.79x | 2.00 | 627.7 |
| contract | 59 | 357.9 | 507.0 | 568.5 | 1.59x | 1.80 | 574.0 |
| bash | 47 | 360.6 | 481.8 | 563.7 | 1.56x | 1.78 | 569.9 |
| poem | 32 | 360.8 | 511.2 | 557.0 | 1.54x | 1.74 | 568.8 |
| spanish | 55 | 359.4 | 536.5 | 580.9 | 1.62x | 1.82 | 567.3 |
| classify | 79 | 353.9 | 516.1 | 582.0 | 1.64x | 1.86 | 466.4 |
| science | 37 | 363.6 | 488.6 | 522.2 | 1.44x | 1.62 | 526.9 |
| javascript | 39 | 363.5 | 547.8 | 637.4 | 1.75x | 1.98 | 629.3 |
| geometry | 68 | 358.0 | 556.6 | 643.3 | 1.80x | 2.01 | 627.7 |
| go | 46 | 360.4 | 510.0 | 577.0 | 1.60x | 1.82 | 538.4 |
| refund | 58 | 357.7 | 552.1 | 624.7 | 1.75x | 1.98 | 608.2 |
| french | 55 | 358.7 | 546.8 | 654.2 | 1.82x | 2.05 | 542.9 |
| chat5 | 128 | 342.0 | 455.8 | 504.4 | 1.48x | 1.65 | 510.0 |
| extract | 84 | 353.3 | 525.9 | 594.5 | 1.68x | 1.90 | 478.5 |
| fable | 41 | 362.3 | 490.3 | 528.4 | 1.46x | 1.65 | 529.2 |
| economics | 40 | 362.2 | 508.9 | 549.9 | 1.52x | 1.71 | 538.6 |
| regexbug | 62 | 357.6 | 525.3 | 595.0 | 1.66x | 1.88 | 588.2 |
| japanese | 44 | 362.2 | 486.4 | 558.1 | 1.54x | 1.74 | 464.9 |
| interview | 48 | 360.8 | 511.1 | 564.4 | 1.56x | 1.76 | 563.8 |
| logic | 56 | 359.5 | 519.2 | 578.5 | 1.61x | 1.81 | 531.7 |

## Stress test

Eight mixed texts in turn (story, correct, to-json, code-explain, german, maths, classify, chat3). The speed is the mean time a
token over the texts. "All right" and "all wrong" give the card its guesses in advance.

| Guesses | Runs | Tokens/s | Slowest step |
|---|---:|---:|---:|
| The guessers on the chip | 42 | 641.2 | 3.65 ms |
| All right (the limit with two guesses a step) | 45 | 934.1 | 3.60 ms |
| All wrong | 35 | 306.2 | 3.68 ms |
| Random mix | 40 | 488.9 | 3.68 ms |
| The guessers on the chip, ten minutes in turn with the other | 233 | 641.5 | 3.74 ms |
| Random mix, ten minutes in turn with the other | 220 | 485.1 | 3.69 ms |

615 runs and 98,889 tokens without a difference.

## Files

`runs/TEXT-s3t.json`: with copied guesses, `-nocopy`: without. The runs without guesses and with two lanes are in the folder of the image
with two lanes.

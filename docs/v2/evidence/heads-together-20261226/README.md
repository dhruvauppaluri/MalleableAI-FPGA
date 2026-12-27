# Heads in one attend and writes in flight, on the card, 2026-12-26

Qwen3-0.6B on the F2 card, 250 MHz, two position lanes and the guesser, interface 6. New against
[two-lane-guesser-20261224](../two-lane-guesser-20261224/README.md): one attend for all heads of a layer
([ADR-0025](../../../adr/0025-heads-in-one-attend.md)), cache writes in flight
([ADR-0026](../../../adr/0026-writes-in-flight.md)), and a guesser trained further on text that the model wrote itself
([own-text-guesser-20261226](../own-text-guesser-20261226/)). The time runs from the last prompt token's result to the last
generated token's and includes the host's work between steps. 160 generated tokens a text, median run of each text,
tokens over time in the groups.

**Eight usual texts: 540.8 tokens/s, from 491.9 on the image before. Twelve new prompts: 514.2 against 357.8 without
guesses on the same image, 1.44 times.** Every generated token of every run equals the integer reference.

| Texts | No guesses | Guesser and copies | Gain | Guesser alone | Older guesser, copies |
|---|---:|---:|---:|---:|---:|
| Eight usual texts | 348.0 | **540.8** | 1.55x | 529.4 | 536.3 |
| Ten other kinds | 358.8 | **515.8** | 1.44x | 507.0 | 516.3 |
| Twelve prompts fixed before the final training | 358.5 | **512.6** | 1.43x | 509.3 | 510.5 |
| Twelve new prompts | 357.8 | **514.2** | 1.44x | 495.1 | 515.0 |

The twelve new prompts were used neither to train nor to choose anything. The column "older guesser" is the same
image with the guesser before the last training round, with copies: that round changes little on these texts.

- A step takes 3.00 ms (median), 99% take at most 3.34 ms, the longest took 3.53 ms.
- First token of a 56-token prompt: 69 ms. The longest text had 404 tokens.
- Runs without guesses also compare every cache word with the reference: 441,798,462 words, all equal.
- The gain ranges from 1.25 (german) to 1.83 times (to-json).

## Every text

| Text | Prompt tokens | No guesses | Guesser and copies | Gain | Tokens a step | Guesser alone |
|---|---:|---:|---:|---:|---:|---:|
| story | 23 | 366.0 | 506.9 | 1.39x | 1.49 | 507.6 |
| code-edit | 100 | 349.7 | 540.1 | 1.54x | 1.66 | 529.3 |
| open-question | 16 | 368.1 | 517.2 | 1.41x | 1.51 | 522.0 |
| new-code | 23 | 367.1 | 578.1 | 1.57x | 1.69 | 584.1 |
| code-explain | 133 | 342.2 | 555.6 | 1.62x | 1.74 | 534.8 |
| summarise | 151 | 339.2 | 515.6 | 1.52x | 1.63 | 526.4 |
| to-json | 170 | 336.3 | 615.9 | 1.83x | 1.95 | 622.7 |
| correct | 243 | 321.3 | 515.1 | 1.60x | 1.71 | 445.2 |
| maths | 68 | 358.6 | 599.9 | 1.67x | 1.79 | 606.0 |
| translate | 75 | 355.1 | 529.3 | 1.49x | 1.59 | 464.4 |
| letter | 43 | 362.4 | 572.3 | 1.58x | 1.69 | 578.0 |
| sql | 67 | 356.9 | 534.9 | 1.50x | 1.61 | 513.7 |
| chat | 72 | 356.9 | 498.3 | 1.40x | 1.50 | 502.9 |
| puzzle | 59 | 357.9 | 479.0 | 1.34x | 1.44 | 489.0 |
| rust | 43 | 360.9 | 511.9 | 1.42x | 1.52 | 531.3 |
| german | 56 | 359.7 | 448.4 | 1.25x | 1.33 | 413.2 |
| debate | 42 | 362.0 | 502.5 | 1.39x | 1.49 | 503.8 |
| timetable | 56 | 358.0 | 512.5 | 1.43x | 1.54 | 520.2 |
| physics | 66 | 358.8 | 579.6 | 1.62x | 1.73 | 592.4 |
| cplusplus | 48 | 360.4 | 497.4 | 1.38x | 1.48 | 497.5 |
| minutes | 66 | 356.4 | 499.5 | 1.40x | 1.51 | 499.2 |
| italian | 53 | 359.7 | 502.1 | 1.40x | 1.50 | 466.3 |
| chat3 | 115 | 347.1 | 499.5 | 1.44x | 1.54 | 509.7 |
| contract | 59 | 357.9 | 507.0 | 1.42x | 1.52 | 521.8 |
| bash | 47 | 360.6 | 481.8 | 1.34x | 1.44 | 491.1 |
| poem | 32 | 360.8 | 511.2 | 1.42x | 1.52 | 521.0 |
| spanish | 55 | 359.4 | 536.5 | 1.49x | 1.60 | 530.9 |
| classify | 79 | 353.9 | 516.1 | 1.46x | 1.57 | 465.9 |
| science | 37 | 363.6 | 488.6 | 1.34x | 1.44 | 488.7 |
| javascript | 39 | 363.5 | 547.8 | 1.51x | 1.62 | 553.7 |
| geometry | 68 | 358.0 | 556.6 | 1.55x | 1.67 | 545.9 |
| go | 46 | 360.4 | 510.0 | 1.42x | 1.52 | 481.6 |
| refund | 58 | 357.7 | 552.1 | 1.54x | 1.66 | 557.4 |
| french | 55 | 358.7 | 546.8 | 1.52x | 1.63 | 474.3 |
| chat5 | 128 | 342.0 | 455.8 | 1.33x | 1.43 | 473.1 |
| extract | 84 | 353.3 | 525.9 | 1.49x | 1.60 | 463.9 |
| fable | 41 | 362.3 | 490.3 | 1.35x | 1.45 | 486.3 |
| economics | 40 | 362.2 | 508.9 | 1.41x | 1.51 | 490.5 |
| regexbug | 62 | 357.6 | 525.3 | 1.47x | 1.58 | 535.8 |
| japanese | 44 | 362.2 | 486.4 | 1.34x | 1.44 | 444.1 |
| interview | 48 | 360.8 | 511.1 | 1.42x | 1.52 | 517.6 |
| logic | 56 | 359.5 | 519.2 | 1.44x | 1.55 | 496.5 |

## Stress test

Eight mixed texts in turn (story, correct, to-json, code-explain, german, maths, classify, chat3). The speed is the mean time a
token over the texts. "Perfect" and "wrong" give the card its guesses in advance.

| Guesses | Tokens/s | Slowest step |
|---|---:|---:|
| All right (the limit with one guess a step) | 654.6 | 3.44 ms |
| The guesser on the chip | 526.2 | 3.55 ms |
| None | 347.6 | |
| All wrong | 323.6 | 3.50 ms |
| Random mix | 412.4 | 3.49 ms |

With two ten-minute runs (guesser, random mix) that is 1,100 runs and 176,353 tokens without a difference. These rows are in
`runs/modes.log` and `runs/soak.log`.

## Files

`runs/TEXT-LABEL.json`: `s3` the guesser of the tables, `s1` the older one, `-nocopy` without copied guesses, `p1` no guesses.

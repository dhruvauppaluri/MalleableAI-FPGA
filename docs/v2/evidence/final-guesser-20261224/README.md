# The final guesser on the card, 2026-12-24

Same chip image as the [first two-lane runs](../two-lane-guesser-20261224/README.md) (Qwen3-0.6B, 250 MHz, `SIDES=2 BATCHED=1
PICK=1`). Only data changed: the guesser's weights and word list, and the basis of the two-stage head. 160 generated tokens a
text, three runs, median, time on the card's clock from the last prompt token's result, host round trips included. Every generated token of every
run equals the integer reference, which decodes greedily without guesses.

Tokens/s, with the gain over no guess on the same image and the share of guesses that are right:

| Texts | No guess | First guesser alone | with copies | Final guesser alone | with copies |
|---|---:|---:|---:|---:|---:|
| Eight texts of the usual kinds | 325.7 | **478.9** (1.47x, 59%) | **485.2** (1.49x, 63%) | **477.0** (1.46x, 60%) | **491.9** (1.51x, 66%) |
| Ten other kinds | 334.6 | **397.9** (1.19x, 30%) | **415.9** (1.24x, 36%) | **435.9** (1.30x, 43%) | **446.3** (1.33x, 47%) |
| Twelve new prompts | 334.7 | **402.7** (1.20x, 31%) | **422.4** (1.26x, 38%) | **424.2** (1.27x, 39%) | **435.9** (1.30x, 43%) |

- The **eight** texts were used throughout development; the first guesser was trained on texts of their kinds.
- The **ten** were written before any was run, then used to choose the final guesser's word list. They are development texts here.
- The **twelve** ([prompts](../../../../tools/f2/prompts/final.json)) were committed before the final training texts were written, and run with the
  final guesser once. No training request shares more than a quarter of its words with one of them. This row is the test.

## What changed

- **Training texts.** Requests of many more kinds and eight more languages (`optimizer/serving/broad_texts.py`), answered by the model itself:
  537,203 new tokens beside the earlier texts. 150 minutes of training on a laptop GPU in all, one seed.
- **Word list.** 8,192 words, from 4,096. On the 18 development texts a list of 16,384 was no faster (first broad guesser: 466.6
  against 467.2 and 428.3 against 431.5 tokens/s alone).
- **Head basis.** Fitted again on text balanced over languages. Over the 30 texts the two-stage head now differs from the full
  head in 2 of about 4,800 tokens, from 15. The columns "First guesser" use the new basis too, so they differ slightly from the
  earlier page.

Share of guesses right on held-out text in software, 8,192 words: usual kinds 72%, English of new kinds 58%, French 46%, German 41%,
Italian 42%, Spanish 47%, Portuguese 47%, Japanese 49%, Russian 37%, Chinese 35%. With the first guesser and its 4,096 words the eight other
languages were between 5% and 11%.

## Every text

### Eight texts of the usual kinds

| Text | No guess | First guesser alone | with copies | Final guesser alone | with copies |
|---|---:|---:|---:|---:|---:|
| story | 342.1 | 479.3 | 466.8 | 491.2 (1.44x, 56%) | 486.6 (1.42x, 56%) |
| code-edit | 327.5 | 499.6 | 490.3 | 470.6 (1.44x, 56%) | 479.8 (1.47x, 61%) |
| open-question | 344.3 | 454.3 | 450.6 | 451.6 (1.31x, 43%) | 447.9 (1.30x, 43%) |
| new-code | 343.0 | 499.7 | 490.1 | 507.9 (1.48x, 62%) | 503.4 (1.47x, 62%) |
| code-explain | 320.0 | 481.5 | 511.3 | 484.5 (1.51x, 64%) | 509.0 (1.59x, 74%) |
| summarise | 317.6 | 470.4 | 456.7 | 481.6 (1.52x, 64%) | 482.3 (1.52x, 66%) |
| to-json | 314.8 | 540.3 | 535.0 | 549.8 (1.75x, 88%) | 541.4 (1.72x, 87%) |
| correct | 301.6 | 423.6 | 492.3 | 405.3 (1.34x, 45%) | 495.3 (1.64x, 79%) |
| **All** | 325.7 | **478.9** (1.47x, 59%) | **485.2** (1.49x, 63%) | **477.0** (1.46x, 60%) | **491.9** (1.51x, 66%) |

### Ten other kinds

| Text | No guess | First guesser alone | with copies | Final guesser alone | with copies |
|---|---:|---:|---:|---:|---:|
| maths | 334.1 | 464.8 | 448.1 | 519.1 (1.55x, 68%) | 491.6 (1.47x, 61%) |
| translate | 330.7 | 352.1 | 423.2 | 380.5 (1.15x, 25%) | 443.5 (1.34x, 46%) |
| letter | 338.2 | 450.1 | 450.4 | 510.3 (1.51x, 64%) | 511.4 (1.51x, 66%) |
| sql | 332.9 | 405.0 | 415.7 | 452.5 (1.36x, 48%) | 466.0 (1.40x, 54%) |
| chat | 332.4 | 407.1 | 403.8 | 445.5 (1.34x, 45%) | 437.8 (1.32x, 44%) |
| puzzle | 334.1 | 414.8 | 417.9 | 426.8 (1.28x, 39%) | 427.0 (1.28x, 40%) |
| rust | 336.9 | 397.8 | 404.9 | 457.9 (1.36x, 48%) | 449.6 (1.33x, 47%) |
| german | 335.4 | 323.6 | 370.4 | 384.4 (1.15x, 25%) | 408.0 (1.22x, 33%) |
| debate | 337.9 | 390.1 | 406.4 | 404.0 (1.20x, 30%) | 414.5 (1.23x, 34%) |
| timetable | 334.0 | 414.0 | 430.2 | 422.7 (1.27x, 38%) | 434.7 (1.30x, 43%) |
| **All** | 334.6 | **397.9** (1.19x, 30%) | **415.9** (1.24x, 36%) | **435.9** (1.30x, 43%) | **446.3** (1.33x, 47%) |

### Twelve new prompts

| Text | No guess | First guesser alone | with copies | Final guesser alone | with copies |
|---|---:|---:|---:|---:|---:|
| physics | 334.5 | 456.2 | 456.3 | 488.7 (1.46x, 58%) | 479.4 (1.43x, 57%) |
| cplusplus | 336.5 | 422.0 | 422.0 | 426.8 (1.27x, 38%) | 415.9 (1.24x, 36%) |
| minutes | 332.5 | 423.3 | 419.8 | 456.0 (1.37x, 50%) | 443.7 (1.33x, 47%) |
| italian | 335.3 | 332.4 | 406.7 | 370.2 (1.10x, 20%) | 437.7 (1.31x, 43%) |
| chat3 | 325.2 | 418.6 | 426.6 | 421.6 (1.30x, 40%) | 421.9 (1.30x, 42%) |
| contract | 334.0 | 408.4 | 404.0 | 405.9 (1.22x, 32%) | 401.7 (1.20x, 32%) |
| bash | 336.7 | 397.4 | 400.8 | 415.0 (1.23x, 34%) | 411.6 (1.22x, 34%) |
| poem | 339.6 | 421.4 | 421.5 | 444.7 (1.31x, 43%) | 441.1 (1.30x, 43%) |
| spanish | 335.2 | 353.6 | 410.8 | 417.7 (1.25x, 36%) | 453.7 (1.35x, 48%) |
| classify | 329.2 | 408.3 | 470.9 | 402.6 (1.22x, 33%) | 473.1 (1.44x, 58%) |
| science | 339.6 | 398.1 | 412.0 | 408.6 (1.20x, 31%) | 409.8 (1.21x, 32%) |
| javascript | 339.3 | 425.0 | 428.7 | 457.6 (1.35x, 47%) | 457.7 (1.35x, 48%) |
| **All** | 334.7 | **402.7** (1.20x, 31%) | **422.4** (1.26x, 38%) | **424.2** (1.27x, 39%) | **435.9** (1.30x, 43%) |

## Latency

Over the 30 texts with copies (9,663 steps): a step takes 3.29 ms in the median, 3.66 ms at the 99th percentile and 3.99 ms at
most, and gives one or two tokens. Prompt tokens run in pairs without guesses, about 1.4 ms a token:

| Prompt tokens | Time to the first token |
|---:|---:|
| 16 | 22 ms |
| 56 | 76 ms |
| 100 | 138 ms |
| 151 | 213 ms |
| 243 | 352 ms |

Tokenizing, compiling the program and loading it are not included. Compiling takes many seconds a prompt.

## Stress test

`tools/f2/stress.py` on eight of the texts (story, correction, to JSON, code explanation, German, maths, classification, chat), with
the final guesser and copies. The host can replace the guess of the network, so the same programs also run with the best and the
worst guesses. Every token of every run is compared with the reference, and the first difference stops the test. The program's memory is
loaded once per text and mode turn, so runs follow each other on what the last one left behind.

| Guesses | Runs | Tokens, all equal | Tokens/s | Slowest step |
|---|---:|---:|---:|---:|
| Always right (given by the host) | 43 | 6,880 | **598.5** | 3.72 ms |
| The guesser with copies | 41 | 6,585 | 474.7 | 3.83 ms |
| Random words or none | 38 | 6,090 | 370.7 | 3.90 ms |
| No guess (another program, from the runs above) | | | 324.8 | |
| Always wrong | 35 | 5,600 | 296.2 | 3.79 ms |
| 15 minutes, the guesser with copies | 661 | 106,166 | 474.6 | 3.83 ms |
| 15 minutes, random words or none | 616 | 98,748 | 375.0 | 3.92 ms |

- 598.5 is the ceiling of one guess a step, not a speed of the system: the right guesses came from the reference. The guesser reaches 79% of it.
- 1,434 runs and 230,069 tokens, no difference, no error or timeout counter of the shell above zero. In 15 minutes the rate of a text moved
  by at most 0.16%.
- The long test is not 30 minutes of pure decoding: about 8 minutes are generated tokens, the rest is prompts, resets and the host between runs.
- The shell reported 14 to 24 W on the core supply (Vccint) during the long test, 26 W at most. That is one supply, sampled every
  30 s across busy and idle time, not the power of the card.

## Files

`runs/TEXT-p1.json` without a guess, `TEXT-old*.json` first guesser, `TEXT-v2*.json` final guesser; `-nocopy` is the guesser alone.
Each holds the cycles of every step.
`stress/` has the counts of the stress test by text.

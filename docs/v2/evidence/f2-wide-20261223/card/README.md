# Wide engine on the F2 card, 2026-12-23

Real hardware: one f2.6xlarge card, 250 MHz, the image of build c6b ([timing](../README.md)).
Times come from the card's cycle counter. Every checked word of every run below equals the
integer reference.

## Speed of one request

Qwen3-0.6B, 28 layers, greedy decoding, 32 prompt and 32 generated tokens, three runs:

| Run | Words checked | First token | Between tokens, median | Decode |
|---|---:|---:|---:|---:|
| Tokens and caches checked (`qwen-32-32.json`) | 11,010,240 | 151.3 ms | 6.609 ms | **151.3 tokens/s** |
| Also writing every output score to memory (`qwen-full.json`) | 40,181,952 | 173.0 ms | 7.288 ms | 137.2 tokens/s |

The narrow engine gave 24.1 tokens/s and 587.8 ms with every score written, so compare it with
the second row: 5.7 times as fast. The first row is ordinary use: nothing reads the scores.

**The speed depends on the context.** A step costs 5.671 + 0.01973 n ms with n tokens of
context (`serve-256.json`, largest error 0.052 ms):

| Context | 32 | 64 | 128 | 256 | 512 | 704 |
|---|---:|---:|---:|---:|---:|---:|
| Tokens/s | 158.7 | 144.2 | 122.0 | 93.3 | 63.4 | 51.1 |

The line also predicts 2,485 steps of the `g-*` runs, on other texts and up to 331 tokens of
context, within 1%.

**Long context** (`n-long-never.json`: 672 prompt and 64 generated tokens, three runs, 126,617,760
checked words, all equal). The decode runs at 51.2 tokens/s and the first token takes 7.42 s. The line
fitted on contexts up to 255 predicts every one of the 64 steps at 672 to 735 tokens within 0.06%, and
the line for two positions predicts the 336 prompt steps from 0 to 670 within 0.8%.

## Where a step goes

`qwen-32-32.json`, mean of 32 decode steps, 1,652,328 cycles: matrix 65.2%, vector and
attention 33.0%, stream starved 1.1%, waiting for the host under 0.1%. Matrix cycles do not change
with the context. `prof-32.txt` and `prof-224.txt` time each command of one layer of made-up
weights: attention takes 7,982 cycles at 33 tokens and 41,758 at 225, matrix work 33,145 and
33,119. Attention is therefore the next limit. (The GATHER line there includes the prompt.)

## Two positions in one step

| Step | Steps | Milliseconds |
|---|---:|---|
| One position | 184 | 5.671 + 0.01973 n |
| Two positions of one request | 74 | 8.870 + 0.03946 n |
| One position of each of two requests, n their mean | 90 | 8.853 + 0.03946 n |

Two requests at 224 to 255 tokens decode 109.2 tokens/s together, against 96.2 for one alone.

## Settings of one request (`settings.json`)

Qwen shape, made-up weights, four layers, 128 prompt and 32 generated tokens, five runs:

| Prefetch hint | Prompt batch | Prompt cycles | Decode step |
|---|---:|---:|---:|
| off | 1 | 28,883,797 | 281,989 |
| off | 2 | 24,507,430 | 282,002 |
| on | 1 | 28,878,737 | 281,956 |
| on | 2 | 24,507,460 | 281,975 |

A batch of two always wins, by 15%. The hint changes nothing (0.02%).

## Guesses of the next token, eight unseen prompts (`n-*.json`, `card_table.py`)

160 generated tokens each, three runs, 1,839,914,325 checked words, all equal. The guesses were computed
in advance (`card_guess2.py`), so **the host's 0.95 ms a guess is not in these speeds**.

| Policy | Tokens/s | Gain | 95% interval over prompts |
|---|---:|---:|---|
| No guesses | 107.1 | | |
| Copied guesses | 107.0 | -0.07% | -0.68 to 0.55 |
| Head without memory, with copies | 110.4 | +3.09% | 0.75 to 5.87 |
| GRU, with copies | 110.5 | +3.20% | 1.05 to 5.38 |
| SSM, with copies | 110.5 | +3.17% | 1.04 to 5.74 |

The lines above predict the decode time of all 40 programs within 0.3%.

## Core power (`power*.json`, `power.py`)

AWS's `fpga-describe-local-image -M` reports the core supply (Vccint) in whole watts. It leaves out HBM and
the other supplies, and its averaging is not documented: the reading climbs for minutes under a constant
load and its history restarts now and then. Four samplings with the card busy 100% of the time, for 76 to
243 s each:

| State | Core supply |
|---|---:|
| Model loaded, idle | 12 W |
| Decoding without a break, last average shown | 16 to 20 W |
| Highest value shown | 21 W |

This is not the power of the card, so no energy for each token is given.

## Pauses

Eight of 39 early runs contain one step that took 126 to 242 ms longer, at a random place. It
was Python's garbage collector stopping the program that refills the command ring. With it off,
eleven runs of the same programs had none (`nogc-*.json`), and `run_card.py` now turns it off.
Medians over three runs were not affected.

## Not measured

Power, sampling, tokenising, compiling, and streaming text to a user. The command list is
prepared in advance. Times exclude loading the model (3 s).

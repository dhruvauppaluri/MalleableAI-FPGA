# Cheaper decode steps, 2026-12-23

Three changes to a decode step of Qwen3-0.6B, each checked for quality on the same unused texts:
the byte key and value cache ([ADR-0019](../../../adr/0019-byte-key-value-cache.md)), one weight image
instead of two, and four inputs a weight pass ([ADR-0020](../../../adr/0020-one-weight-image-four-inputs.md)).

## Quality

The integer reference, which the hardware matches bit for bit, against the floating-point model, with
every token of the text given. 14 documents not used before, 479 predictions each: eight
manual pages and six files of installed Python packages. The settings were fixed first; no setting was
chosen on these texts, and they are now used up. `quality-split.json` has names and hashes, not the texts.

| Variant | Same next token | Lowest document | Loss |
|---|---:|---:|---:|
| Before: two weight images, 32-bit cache | 96.75% | 94.99% | +0.16% |
| Byte cache | 94.80% | 90.81% | +0.56% |
| One weight image | 95.72% | 93.74% | +0.38% |
| Both | 94.01% | 91.44% | +0.83% |
| Limit | 90% | | +5% |

The shifts of the byte cache (`qwen3-0.6b-shifts.npy`) come from other texts
(`qwen3-0.6b-shifts.json`, `tools/calibrate_kv8.py`).

## Card, one weight image on the existing chip image

`card/qwen-32-32-single-pass.json`: the image of [f2-wide-20261223](../f2-wide-20261223/README.md),
unchanged, with a program that reads one weight image. 32 prompt and 32 generated tokens, three runs,
11,010,240 checked words, all equal to the reference.

| Program | First token | Between tokens, median | Decode |
|---|---:|---:|---:|
| Two weight images | 151.3 ms | 6.609 ms | 151.3 tokens/s |
| One weight image | 119.0 ms | 4.678 ms | **213.8 tokens/s** |

Eight real prompts, 160 generated tokens each, no guesses, three runs each, 367,982,865 checked words, all
equal (`card/text-*.json`). The earlier column is the two-image program on the same card and prompts
([f2-wide-20261223](../f2-wide-20261223/README.md)); its generated texts can differ, since the arithmetic does.

| Prompt | Prompt tokens | Two images | One image | |
|---|---:|---:|---:|---:|
| open question | 16 | 132.3 | 177.8 | 1.34x |
| new code | 23 | 130.3 | 174.2 | 1.34x |
| story | 23 | 130.3 | 174.2 | 1.34x |
| code edit | 100 | 108.8 | 137.7 | 1.27x |
| code explanation | 133 | 101.6 | 126.4 | 1.24x |
| summary | 151 | 98.1 | 121.0 | 1.23x |
| to JSON | 170 | 94.6 | 115.8 | 1.22x |
| correction | 243 | 83.3 | 99.2 | 1.19x |
| All, tokens over time | | 107.1 | **135.0** | 1.26x |

The gain shrinks with length because the 32-bit cache of this image takes a growing share of the step.

## Card, byte cache and four inputs in a new chip image, 2026-12-24

`card/byte-cache/`: the one-lane image (`KV8=1`, `INPUTS=4`, source 0c3df48) meets 250 MHz after routing
with 0.013 ns to spare, and ran on the F2 card. Same eight prompts and 160 generated tokens each, three
runs each, 293,161,779 checked words, every token and cache word equal to the integer reference. The last column adds a
guess of the next token to each step.

| Prompt | Prompt tokens | One image, 32-bit cache | Byte cache | | With guesses |
|---|---:|---:|---:|---:|---:|
| open question | 16 | 177.8 | 258.7 | 1.46x | 240.3 |
| new code | 23 | 174.2 | 257.9 | 1.48x | 281.0 |
| story | 23 | 174.2 | 257.9 | 1.48x | 276.6 |
| code edit | 100 | 137.7 | 249.4 | 1.81x | 263.2 |
| code explanation | 133 | 126.4 | 245.3 | 1.94x | 270.4 |
| summary | 151 | 121.0 | 243.4 | 2.01x | 275.9 |
| to JSON | 170 | 115.8 | 241.3 | 2.08x | 310.1 |
| correction | 243 | 99.2 | 233.9 | 2.36x | 271.7 |
| All, tokens over time | | 135.0 | **248.2** | 1.84x | 272.4 |

**The guesses are not live.** They were computed beforehand (`head-0`, the guesser
without memory), and the time to make them is not in the figure, so 272.4 is an
upper bound for this image, not a rate it can serve. 248.2 has no such exclusion. Copied guesses give 254.6.

A step without a guess now costs 3.69 ms and 0.0018 ms for
every past token (least squares over the eight texts); the first
image needed 5.67 ms and 0.0197 ms. Generated texts can differ between the columns, since the
arithmetic does; the quality of this variant is the row "Both" above (94.01% same next token, against
96.75% for the first design).

32 prompt and 32 generated tokens, five runs each, all tokens equal (`qwen-32-32-*.json`; the 32-bit
cache column is the earlier chip image):

| Program | 32-bit cache | Byte cache | First token | Between tokens, median |
|---|---:|---:|---:|---:|
| Two weight images | 151.3 | 175.0 | 112.1 ms | 5.714 ms |
| One weight image | 213.8 | **264.9** | 80.5 ms | 3.775 ms |

The two-lane image and the guesser on the card came later: [485.3 tokens/s](../two-lane-guesser-20261224/README.md).

## Simulation, two position lanes and batched commands

One layer of the Qwen3-0.6B shape with a vocabulary of 32, after 16 prompt tokens
(`make test-f2-lanes`, `test-f2-lanes-qwen`, `test-batched-ops` check the words):

| Design | One position | Two positions |
|---|---:|---:|
| Byte cache, one image, four inputs | 30,038 | 43,304 |
| With a second lane ([ADR-0021](../../../adr/0021-second-position-lane.md)) | 30,038 | 33,438 |

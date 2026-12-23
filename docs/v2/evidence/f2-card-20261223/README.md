# First F2 card results, 2026-12-23

Real hardware: one f2.6xlarge card, image built from commit b0dac81
([timing](../f2-shell-20261223/README.md)), 250 MHz. Compiler and tools as in 92f5c3b.
Command: `tools/f2/run_card.py --card ... --repeat N`. Each run starts with a model load.

| Run | Runs | Words checked | First token | Between tokens (median) | Decode |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B, 4 prompt + 4 decode | 3 | 5,022,744, all equal | 70.0 ms | 52.8 ms | 19.0 tokens/s |
| Qwen3-0.6B, 32 prompt + 32 decode | 3 | 40,181,952, all equal | 587.8 ms | 55.4 ms | 18.1 tokens/s |
| One Qwen3-shaped layer, made-up weights | 5 | 83,240, all equal | 2.2 ms | 1.7 ms | not a model |

The same image, with the compiler reading the main weights once for both input parts
(`qwen-32-32-pair.json`):

| Run | Runs | Words checked | First token | Between tokens (median) | Decode |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B, 32 prompt + 32 decode | 3 | 40,181,952, all equal | 587.8 ms | 41.6 ms | 24.1 tokens/s |

Loading the 1.2 GB model image takes 2.6 s and is not in these times.

## What is measured

- Greedy decode of one sequence. The card picks each token and feeds it to the next step.
- The whole command list is compiled beforehand. Tokenising, compiling and streaming text to a
  user are not included.
- The host's own clock agrees: 249.999 MHz, 588.2 ms to first token, 18.06 tokens/s.
- "All equal" means equal to the integer reference. It is not a new model quality result.
- The prompt is four tokens repeated, so the generated text soon repeats too.
- Power was not measured.

## Where a decode step went before the shared pass (32 + 32 run, mean of 32 steps)

| Counter | Cycles | Share |
|---|---:|---:|
| Whole step | 13,849,336 | 100% |
| Matrix | 11,807,719 | 85.3% |
| Vector | 1,676,540 | 12.1% |
| Waiting for memory copies | 251,580 | 1.8% |
| Weight stream starved | under 1 | 0% |
| Waiting for the host | 6 | 0% |

Matrix cycles do not change with context; vector cycles grow with it. The matrix engine
takes about one 128-byte beat a cycle (11,574,412 beats) and never waits for one, so its
width limits decode, not memory bandwidth or the host.

## Models the image refuses

The tiny and stories shapes stop with a command error at their first rotary command. The
image has a head size of 128 and they use 8. A simulator built with the image's settings
stops at the same command (35 of 409, 50 of 1,921), so the card is behaving correctly.

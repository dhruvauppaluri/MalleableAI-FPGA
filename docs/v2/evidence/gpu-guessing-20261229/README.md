# The laptop GPU with guessing, on the card's 60 real conversations, 2026-12-29

An NVIDIA GeForce RTX 5070 Ti Laptop GPU (672 GB/s peak) with llama.cpp build 13721 and Qwen3-0.6B in 8 bits (Q8_0) got the exact prompts that the
card had in [public-chats](../public-chats/): 60 threads, 180 turns, greedy, one at a time, at most as many tokens as the card's answer.
`tools/gpu/guess_speed.py` measures from the first new token to the last. Median of three rounds a turn, total tokens over total time.

| | Tokens/s | Card over GPU, 95% interval | Threads where the card is faster |
|---|---:|---:|---:|
| GPU, no guessing | 442.4 | 1.25x [1.21, 1.29] | 59 of 60 |
| GPU, no guessing, token chosen on the GPU | 467.9 | 1.18x [1.15, 1.22] | 58 |
| GPU, copied guesses (`ngram-simple` 4/4) | 447.0 | 1.24x [1.20, 1.28] | 55 |
| GPU, copied guesses (`--spec-default`) | 476.7 | 1.16x [1.13, 1.20] | 51 |
| GPU, the same, token chosen on the GPU | **481.7** | **1.15x** [1.11, 1.19] | 52 |
| Card, no guessing | 327.1 | | |
| Card, full system | **554.3** | | |

- **Choice of settings:** 20 settings on the 42 texts of `tools/gpu/texts.json` ([tuning.json](tuning.json)), not on these threads. There no setting that
  guessed was faster than none. The two best that guess, and both without, then ran here. `--spec-default` with the choice on the GPU was added for the rerun below.
- **A fault, corrected:** `--spec-default` keeps its copies between requests, so in a second round it copied its own answers of the first (600 tokens/s).
  Those rows are left out. It ran again with a new server for each of three rounds.
- **Limits:** these are the copied guesses of llama.cpp. A GPU with small trained guessers, as the card has, was not measured and may be faster than
  the card. The two 8-bit formats differ, so the texts do too. Power of the card was not measured. The GPU's count holds the last token of an
  answer and the card's does not, which favours the GPU a little.

`threads.json.gz` has every run without texts, `results.json` the table.

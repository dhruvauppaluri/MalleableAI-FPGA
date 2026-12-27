# The same model on a laptop GPU, 2026-12-26

Qwen3-0.6B on an NVIDIA GeForce RTX 5070 Ti Laptop GPU (672 GB/s peak memory rate), one text at a time, **without guessing**. For comparison
with [the card](../three-lanes-20261226/README.md), which reads its weights at 256 GB/s.

## llama.cpp (build 13721, all layers on the GPU)

256 generated tokens, 20 runs each, no prompt. Raw output in [llama](llama/).

| Format | Median tokens/s | Fastest run |
|---|---:|---:|
| 8 bits (Q8_0) | **469.3** | 509.1 |
| 16 bits | 261.6 | 274.8 |
| 32 bits | 160.9 | 174.6 |

In the 8-bit and 32-bit sets one of the 20 runs reports a speed of almost zero, a fault of the timing. The median is used for that reason; the
mean of the 8-bit set, 447.9, includes it.

## Against the card, tokens/s

| | Card | Card over GPU in 8 bits |
|---|---:|---:|
| Eight usual texts, with the guessers | 667.5 | 1.42x |
| Twelve new prompts, with the guessers | 578.0 | 1.23x |
| Eight usual texts, no guesses (two-lane image) | 348.0 | 0.74x |

Limits of this comparison:

- A GPU can also guess tokens. That was not measured here.
- The GPU wrote 256 tokens from an empty prompt, the card 160 tokens after each text's prompt.
- The two 8-bit formats differ: Q8_0 on the GPU, two INT8 parts for each input on the card.
- Power was not measured on the card, so there is no comparison of energy.

## PyTorch

`tools/gpu/decode_speed.py` on 14 of the card's texts: 168.4 tokens/s in 16 bits, 108.1 in 32 ([pytorch.json](pytorch.json)). llama.cpp is faster, so it
is the comparison above. The entries under `equal` in that file are estimates for other memory rates, not measured speeds.

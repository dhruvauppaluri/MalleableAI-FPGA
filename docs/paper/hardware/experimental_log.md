# Experimental log: hardware paper

Every number in the paper comes from this file. "Card" is one f2.6xlarge; "simulation" is
Verilator and is never given as a speed of the card.

## Setup

AMD VU47P in AWS EC2 F2, small shell, HDK 2.4.1, Vivado 2025.2, one 250 MHz clock.
Qwen3-0.6B, 28 layers, INT8 weights with a residual correction. Greedy decoding of one
sequence. Times exclude loading the model, tokenizing and compiling the command list.

## H1. Narrow engine, 128 weight bytes a cycle (card, 2026-12-23)

[Evidence](../../v2/evidence/f2-card-20261223/README.md). 32 prompt and 32 generated tokens,
three runs, 40,181,952 words checked, all equal to the integer reference.

| Weight passes for the two input parts | First token | Between tokens, median | Decode |
| --- | ---: | ---: | ---: |
| Separate | 587.8 ms | 55.4 ms | 18.1 tokens/s |
| Shared | 587.8 ms | 41.6 ms | 24.1 tokens/s |

Step before the shared pass, mean of 32 steps: 13,849,336 cycles, 85.3% matrix, 12.1% vector,
1.8% waiting for copies. The matrix engine never waited for weights, so its width was the limit.
The shell build met 250 MHz with 0.001 ns to spare and used 114,747 LUTs in the user's design.

## H2. Wide engine, 1,024 weight bytes a cycle

Not on the card yet. Pending: timing after routing, resources, tokens/s, time per operation,
context lengths, two requests in one pass.

## H3. Published speeds, checked against the paper text on 2026-12-23

| Work | Model | Board | Precision | Tokens/s | How obtained |
| --- | --- | --- | --- | ---: | --- |
| DFX | GPT-2 345M | one U280 | FP16 | 93.10 | prototype, 64 in and 64 out |
| StreamTensor | GPT-2 | U55C | W4A8 | 229.61 | on board, 256 in and 256 out |
| LoopLynx | GPT-2 345M | U50, one node | W8A8 | 151.7 | cycle-accurate simulation |
| HLSTransform | 110M Llama-style | VU9P (AWS F1) | INT8 | 57.11 | system simulation |
| LlamaF | TinyLlama 1.1B | ZCU102 | W8A8 | 1.478 | on board |
| Hummingbird | LLaMA3-8B | KV260 / ZCU104 | W4 | 4.8 / 8.6 | deployed on board |

Speeds found in other papers are not used until checked the same way.

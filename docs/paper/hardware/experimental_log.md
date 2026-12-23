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

Card, 2026-12-23 ([timing and resources](../../v2/evidence/f2-wide-20261223/README.md),
[runs](../../v2/evidence/f2-wide-20261223/card/README.md)). The routed design meets 250 MHz: setup
+0.035 ns, hold +0.010 ns, no routing errors. The user's design takes 199,885 LUTs, 253,027
registers, 2,180 DSPs, 216 UltraRAM, 221 + 14 block RAM.

Qwen3-0.6B, 32 prompt and 32 generated tokens, three runs, all words exact:

| Run | Words checked | First token | Between tokens, median | Decode |
| --- | ---: | ---: | ---: | ---: |
| Tokens and caches checked | 11,010,240 | 151.3 ms | 6.609 ms | 151.3 tokens/s |
| Also writing every output score, as in H1 | 40,181,952 | 173.0 ms | 7.288 ms | 137.2 tokens/s |

Like for like, the decode is 5.7 times as fast as H1 (137.2 against 24.1).

A step takes 5.671 + 0.01973 n ms with n tokens of context (184 steps, largest error 0.052 ms):
158.7 tokens/s at 32, 144.2 at 64, 122.0 at 128, 93.3 at 256. The line predicts 2,485 steps of
other texts, up to 331 tokens, within 1%.

Long run: 672 prompt and 64 generated tokens, three runs, 126,617,760 checked words equal. Decode 51.2
tokens/s at contexts 672 to 735; first token 7.42 s (336 steps of two positions). The line fitted on
contexts up to 255 predicts each of these 64 steps within 0.06%. Over all 2,176 one-position steps
collected for the context plot (0 to 402 and 672 to 735) its largest error is 0.92%.

Core supply (Vccint only, whole watts, averaging undocumented, HBM not included): 12 W with the model loaded and
idle; 16 to 20 W on the meter's average and at most 21 W while decoding without a break. No energy claim.

Mean of 32 decode steps, 1,652,328 cycles: matrix 65.2%, vector and attention 33.0%, stream
starved 1.1%. One layer: attention 7,982 cycles at 33 tokens and 41,758 at 225; matrix work
33,145 and 33,119. The limit has moved from the matrix engine to attention.

Two positions of one request take 8.870 + 0.03946 n ms, one of each of two requests 8.853 +
0.03946 n. Two requests at 224 to 255 tokens decode 109.2 tokens/s together, one alone 96.2.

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

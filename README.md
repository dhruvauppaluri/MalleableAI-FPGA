# MalleableAI-FPGA

An FPGA accelerator for running small language models, built from scratch: my own RTL, a
compiler that turns a Llama-style decoder into a stream of hardware commands, and a chip that
guesses its own next word. It runs on a real card, an AWS EC2 F2 instance (AMD Virtex
UltraScale+ VU47P with HBM), at 250 MHz.

**Qwen3-0.6B writes 667 tokens/s on the card, for one user, with every token equal to plain
greedy decoding.**

[See the chip work, step by step](https://dhruvauppaluri.github.io/project-malleable-fpga-ai.html) on the project page, or
[watch a replay of recorded runs](https://dhruvauppaluri.github.io/malleable-live.html).

![Tokens per second for six versions of the design on the same eight texts: 107, 135, 248, 492, 541 and 667](docs/images/progress.png)

## Results, measured on the card

| Texts | No guessing | Two lanes | Three lanes | Gain over no guessing |
| --- | ---: | ---: | ---: | ---: |
| 8 texts of the usual kinds | 348.0 | 540.8 | **667.5** | 1.92× |
| 10 other kinds (maths, German, SQL, letters, ...) | 358.8 | 515.8 | **587.8** | 1.64× |
| 12 prompts also used to test earlier versions | 358.5 | 512.6 | **580.2** | 1.62× |
| 12 new prompts, never used to train or to choose anything | 357.8 | 514.2 | **578.0** | 1.62× |

Tokens/s, 160 generated tokens a text, three runs, host round trips included. The
[full results](docs/v2/evidence/three-lanes-20261226/README.md) list every text. 578 is the speed to expect on new text.

- **The first version on this card gave [18 to 24 tokens/s](docs/v2/evidence/f2-card-20261223/README.md)**, on a shorter
  test. The steps since then are listed below.
- **Steady.** A step takes 3.15 ms and 99% of them finish within 3.5 ms. A 56-token prompt gets its
  first token after 50 ms, a 243-token prompt after 217 ms.
- **The guesses never change the text.** They only decide how many tokens a step gives.

## Against a GPU

Guessing is part of this design, so it counts here. With it, the card writes **1.42×** as many tokens/s as an NVIDIA GeForce RTX 5070 Ti
Laptop on the usual texts, and **1.23×** as many on the new prompts. The GPU has about 2.6 times the memory bandwidth
this design uses.

![Tokens per second: NVIDIA RTX 5070 Ti Laptop without guessing 469; this chip without guessing 348, with guessing 578 on twelve new prompts and 667 on eight familiar texts](docs/images/gpu.png)

The GPU ran the same model in 8 bits with llama.cpp and **without guessing** (256 tokens, median of 20 runs). A GPU can guess too, and
that has not been measured. With guessing off on both, the GPU is faster, 469 to 348 ([details](docs/v2/evidence/gpu-5070ti-20261226/README.md)).

## How it works

Generating text one token at a time is limited by memory traffic more than by arithmetic: every new
token rereads all of the model's weights. So the design tries to get more than one token from each reading.

![The weights are read once into the matrix engine, which feeds three lanes: the last token, the first guess, and the guess after it or a second try. Two guessers on the same engine prepare the next guesses.](docs/images/three-lanes.png)

1. **One reading of the weights, three positions.** The weights stream from 32 HBM ports into a wide matrix
   engine. Three lanes use the same stream: one computes the next token, the others check guesses
   ([ADR-0021](docs/adr/0021-second-position-lane.md), [ADR-0027](docs/adr/0027-three-lanes.md)).
2. **The chip makes the guesses itself.** Two small trained networks run on the same engine, in the same step. The first
   guesses the next token, the second the one after it. They prepare guesses for every outcome, so every
   step starts with some ([ADR-0023](docs/adr/0023-guesser-on-the-chip.md)).
3. **The third lane goes where it helps.** If the first guess looks sure, it checks the token after that guess, and a step can give three
   tokens. If not, it checks the second-best guess instead.
4. **Picking a token without reading the whole vocabulary.** A quick score finds a short list among 151,936 words and
   only those are computed exactly ([ADR-0024](docs/adr/0024-two-stage-head.md)).
5. **A byte cache.** The model's memory of the text is stored in bytes, so long texts hardly slow it down
   ([ADR-0019](docs/adr/0019-byte-key-value-cache.md)).

| Step, same eight texts | Tokens/s |
| --- | ---: |
| [One lane, byte cache](docs/v2/evidence/kv8-20261223/README.md) | 248.2 |
| [Two-lane image](docs/v2/evidence/two-lane-guesser-20261224/README.md), one position a step | 246.2 |
| and batched commands | 279.0 |
| and the two-stage head | 325.8 |
| and the first guesser with copied guesses | 485.3 |
| [and the guesser trained further](docs/v2/evidence/final-guesser-20261224/README.md) | 491.9 |
| [and all attention heads in one command, cache writes in flight, more guesser training](docs/v2/evidence/heads-together-20261226/README.md) | 540.8 |
| [and a third lane with a second guesser](docs/v2/evidence/three-lanes-20261226/README.md) | **667.5** |

## Stress test

| Guesses, eight mixed texts | Tokens/s |
| --- | ---: |
| Always right (the ceiling of this design, not a real speed) | 934.1 |
| The guessers on the chip, with copied guesses | 641.2 |
| Always wrong | 306.2 |

With good, bad and random guesses, 615 runs gave 98,889 tokens, every one correct
([details](docs/v2/evidence/three-lanes-20261226/README.md#stress-test)).

## Limits

- **One model, one user, greedy decoding.**
- **Without guessing, a laptop GPU is faster**, and guessing on a GPU has not been measured ([above](#against-a-gpu)).
- **The number format costs some accuracy.** It picks the same next token as the floating-point model for 94.0% of
  test positions. Guessing adds no error to that. The two-stage head picked another token than the full head in 2 of about 4,800.
- **Long prompts start slowly**, about 0.9 ms a token, because prompts are read three tokens at a time.
- **The gain depends on the text.** Over the 42 texts it ranges from 1.36× to 2.47×.
- The guessers are from one line of training runs. Power has not been measured.
- The image meets 250 MHz with nothing to spare and uses 75% of the DSP blocks.

The design went through one major rewrite. Version 1 compiled four separate hardware
"personalities" around a vendored OpenTPU core. Version 2 replaced them with one
runtime-configured fabric ([ADR-0011](docs/adr/0011-retire-opentpu-use-v2-fabric.md)).
Version 1 is preserved at tag `v1-four-personality-baseline`.

## Layout

```text
rtl/f2/           AWS F2 shell, bridges and card top
rtl/controller/   command state machine, vector ops, fabric configuration
rtl/compute/      stream_gemv weight-streaming matrix engine
rtl/memory/       banked scratch memory, wide AXI stream reader, DMA, sequence state engine
                  and block tables, HBM lanes (striped reader, lane fabric, 512/256 adapter, benchmark)
rtl/arith/        exact pipelined and sequential dividers
compiler/         integer reference model, decoder lowering, code generation
sim/              test benches, fixture generators, benchmarks
tests/            host unit tests
docs/v2/          architecture, audit, contracts, evidence
```

## Running it

Requires Icarus Verilog 12, Verilator 5, Yosys, and Python 3 with NumPy.

```sh
make test-rtl          # every RTL regression
make test-v2-stream    # streaming engine and streamed decoder fixtures
make test-v2-arith     # exact dividers and extreme-value vector ops
make verify            # tests, Verilator lint, and Yosys synthesis
```

To reproduce the benchmark table:

```sh
make build/scaled_checkpoint/Vv2_axi_top_tb build/scaled_legacy/Vv2_axi_top_tb
PYTHONPATH=. python3 sim/benchmark_stream.py build/scaled_checkpoint/Vv2_axi_top_tb out.json \
  --legacy build/scaled_legacy/Vv2_axi_top_tb
```

## Further reading

- [Project state](docs/v2/PROJECT_STATE.md) and [next steps](docs/v2/NEXT_STEPS.md)
- [Sequence state engine plan](docs/v2/SEQUENCE_STATE_ENGINE_PLAN.md), [remaining work](docs/v2/REMAINING_WORK_PLAN.md) and [HBM benchmark](docs/v2/HBM_BENCHMARK.md)
- [Architecture audit](docs/v2/AUDIT_20261130.md) and [design critique](docs/v2/DESIGN_CRITIQUE.md)
- [Integer decoder contract](docs/v2/SCALED_INTEGER_CONTRACT.md) and [numerical validation](docs/v2/NUMERICAL_VALIDATION.md)
- [Hardware counters](docs/v2/TELEMETRY.md)

# MalleableAI-FPGA

An FPGA accelerator for running small language models, built from scratch: my own RTL, a
compiler that turns a Llama-style decoder into a stream of hardware commands, and a chip that
guesses its own next word. It runs on a real card, an AWS EC2 F2 instance (AMD Virtex
UltraScale+ VU47P with HBM), at 250 MHz.

**Qwen3-0.6B writes 541 tokens/s on the card, for one user, with every token equal to plain
greedy decoding.**

## Results, measured on the card

| Texts | No guessing | With the guesser and copied guesses | Gain |
| --- | ---: | ---: | ---: |
| 8 texts of the usual kinds | 348.0 | **540.8** | 1.55× |
| 10 other kinds (maths, German, SQL, letters, ...) | 358.8 | **515.8** | 1.44× |
| 12 new prompts, never used to train or to choose anything | 357.8 | **514.2** | 1.44× |

Tokens/s, 160 generated tokens a text, three runs, host round trips included. The
[full results](docs/v2/evidence/heads-together-20261226/README.md) list every text.

The hardware changes behind these numbers are described in [ADR-0025](docs/adr/0025-heads-in-one-attend.md) and
[ADR-0026](docs/adr/0026-writes-in-flight.md). Their code is not on `main` yet: `main` is the version before, at 491.9 tokens/s.

- **The first version on this card gave [18 to 24 tokens/s](docs/v2/evidence/f2-card-20261223/README.md)**, on a shorter
  test. The steps since then are listed below.
- **Steady.** A step takes 3.0 ms and 99% of them finish within 3.4 ms. A 56-token prompt gets its
  first token after 69 ms, a 243-token prompt after 318 ms.
- **The guesses never change the text.** They only decide how many tokens a step gives.

## How it works

Generating text one token at a time is limited by memory traffic more than by arithmetic: every new
token rereads all of the model's weights. So the design tries to get more than one token from each reading.

1. **One reading of the weights, two positions.** The weights stream from 32 HBM ports into a wide matrix
   engine. Two lanes use the same stream: one computes the next token, the other checks a guess for
   the one after ([ADR-0021](docs/adr/0021-second-position-lane.md)).
2. **The chip makes the guesses itself.** A small trained network runs on the same engine, in the same step, and
   takes about 2% of its time. It prepares a guess for both outcomes, right or wrong, so every
   step starts with one ([ADR-0023](docs/adr/0023-guesser-on-the-chip.md)).
3. **Picking a token without reading the whole vocabulary.** A quick score finds a short list among 151,936 words and
   only those are computed exactly ([ADR-0024](docs/adr/0024-two-stage-head.md)).
4. **A byte cache.** The model's memory of the text is stored in bytes, so long texts hardly slow it down
   ([ADR-0019](docs/adr/0019-byte-key-value-cache.md)).

| Step, same eight texts | Tokens/s |
| --- | ---: |
| [One lane, byte cache](docs/v2/evidence/kv8-20261223/README.md) | 248.2 |
| [Two-lane image](docs/v2/evidence/two-lane-guesser-20261224/README.md), one position a step | 246.2 |
| and batched commands | 279.0 |
| and the two-stage head | 325.8 |
| and the first guesser with copied guesses | 485.3 |
| [and the guesser trained further](docs/v2/evidence/final-guesser-20261224/README.md) | 491.9 |
| [and all attention heads in one command, cache writes in flight, more guesser training](docs/v2/evidence/heads-together-20261226/README.md) | **540.8** |

## Stress test

| Guesses, eight mixed texts | Tokens/s |
| --- | ---: |
| Always right (the ceiling of this design, not a real speed) | 654.6 |
| The guesser on the chip, with copied guesses | 526.2 |
| Always wrong | 323.6 |

With good, bad and random guesses, 1,100 runs gave 176,353 tokens, every one correct
([details](docs/v2/evidence/heads-together-20261226/README.md#stress-test)).

## Limits

- **One model, one user, greedy decoding.**
- **A laptop GPU is faster without guessing.** A GeForce RTX 5070 Ti Laptop runs the same model in 8 bits (llama.cpp) at 469
  tokens/s, with 2.6 times the memory bandwidth this design uses. The card does 348 without guessing and 541 with it. Guessing on the GPU has not been measured.
- **The number format costs some accuracy.** It picks the same next token as the floating-point model for 94.0% of
  test positions. Guessing adds no error to that. The two-stage head picked another token than the full head in 2 of about 4,800.
- **Long prompts start slowly**, about 1.3 ms a token, because prompts are read two tokens at a time.
- **The gain depends on the text.** Over the 42 texts it ranges from 1.25× to 1.83×.
- The guesser is from one line of training runs. Power has not been measured.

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

# MalleableAI-FPGA

An FPGA accelerator for running small language models, built from scratch: my own RTL, a
compiler that turns a Llama-style decoder into a stream of hardware commands, and a chip that
guesses its own next word and adapts its guesses to the person using it. It runs on a real card, an AWS EC2 F2 instance (AMD Virtex
UltraScale+ VU47P with HBM), at 250 MHz.

**Qwen3-0.6B writes 554 tokens/s on the card over 60 real conversations, and 674 tokens/s on familiar texts, for one user at
a time. Every token equals plain greedy decoding.**

[See the chip work, step by step](https://dhruvauppaluri.github.io/project-malleable-fpga-ai.html) on the project page, or
[watch a replay of recorded runs](https://dhruvauppaluri.github.io/malleable-live.html).

![Tokens per second for seven versions of the design on the same eight texts: 107, 135, 248, 492, 541, 667 and 674](docs/images/progress.png)

## Results, measured on the card

### Real conversations

60 conversations written by people, drawn at random from a public set ([OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1))
after everything was fixed. 25 are in English, the others in eight more languages.

| | Tokens/s | Gain |
| --- | ---: | ---: |
| No guessing | 327.1 | |
| The guessers on the chip alone | 491.4 | 1.50× |
| **Guessers that adapt to the conversation** | **554.3** | **1.69×** |

- **Every conversation gains**, from 1.24× to 2.34×.
- **Adapting gives 13%** over the guessers alone: 6% in English and 17% in other languages, where the guessers alone are weaker.
  One of the 60 ran 1.8% slower with it.
- **Checked.** All 37,748 answer tokens, with 96 more chats by 24 people, equal the exact reference
  ([rules](docs/v2/workload-guessers/MANIFEST.md), [results](docs/v2/workload-guessers/LOG.md)).

### Standard tests, answered by the card itself

| | No guessing | Everything on | Gain |
| --- | ---: | ---: | ---: |
| [Spec-Bench](https://github.com/hemingkx/Spec-Bench), 480 questions of six kinds | 304.3 | **519.5** | **1.71×** |
| GSM8K, 1,319 school maths problems | 344.4 | **652.2** | **1.89×** |

- **Every question of both got faster.** Spec-Bench goes from 1.46× (translation) to 1.90× (maths).
- **The chip's whole numbers cost little.** The card solves 60.0% of GSM8K, the original model 61.6%. The gap could be chance: the
  95% interval is −3.7 to +0.5 points. Two tests with given choices show no loss.
- **A bigger model runs on the same chip image.** Qwen3-1.7B, with guessers of its own, writes **188.1 tokens/s against 119.1 without
  guessing: 1.58×** on the same 60 conversations. Copied guesses alone give 1.12×. All 28,228 answer tokens equal the exact reference.
- **Less energy per token.** Over the 60 conversations, prompts included, the FPGA's core draws about 33 W with everything on and 32 W without
  guessing: 70 against 107 mJ for each answer token, 35% less. An earlier version of this page said 44%; that run mixed idle time into its average.
  Memory, board and host are not included.

Rules and results: [manifest](docs/v2/workload-guessers/MANIFEST.md), [evidence](docs/v2/evidence/corrected-card-20261230/README.md).

### Longer chats with simulated people

Eighteen simulated people, written after everything was fixed and used for no training or choice: 72 chats, 234 turns.

| | Tokens/s | Gain |
| --- | ---: | ---: |
| No guessing | 314.0 | |
| The guessers on the chip alone | 490.1 | 1.56× |
| **Guessers that adapt to the person** | **545.3** | **1.74×** |
| Every guess right (the limit of this chip, not a real speed; measured just before the last fix) | about 835 | 2.65× |

- **Everyone gains.** The person who gains least still gets 1.54×.
- **Quick answers.** The first token of a later turn comes after 38 ms. If the message is read while it is typed, it comes
  after 5 ms (typing was played back from a script).
- **Checked.** All 32,120 answer tokens equal the exact reference. Another 724 random requests, made to break it, did not
  ([full results](docs/v2/evidence/resident-20261229/README.md)).

### Single texts

| Texts | No guessing | Two lanes | Three lanes | Newest guessers | Gain over no guessing |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 texts of the usual kinds | 348.0 | 540.8 | 667.5 | **674.1** | 1.94× |
| 10 other kinds (maths, German, SQL, letters, ...) | 358.8 | 515.8 | 587.8 | **620.5** | 1.73× |
| 12 prompts also used to test earlier versions | 358.5 | 512.6 | 580.2 | **596.4** | 1.66× |
| 12 new prompts, never used to train or to choose anything | 357.8 | 514.2 | **578.0** | not run | 1.62× |

Tokens/s, 160 generated tokens a text, three runs, host round trips included. The no-guessing column is from the two-lane
image. The [three-lane results](docs/v2/evidence/three-lanes-20261226/README.md) list every text.

- **The first version on this card gave [18 to 24 tokens/s](docs/v2/evidence/f2-card-20261223/README.md)**, on a shorter
  test. The steps since then are listed below.
- **Steady.** On these texts a step takes 3.15 ms and 99% of them finish within 3.5 ms (26 December).
- **The guesses never change the text.** They only decide how many tokens a step gives.

## It adapts to the person

The guessers can only name words from a list of 8,192. The host rewrites that list before every request, from the prompt and
from what the person did recently. Code words move in for someone who codes. Spanish words move in when they switch to Spanish,
and the code words come back when the code does. Nobody tells it the subject. The change is about 1 MB of data, takes about 5 ms and
needs no training and no new chip, because the hardware commands name places in the list and never words.

![Left: tokens per second for 18 simulated people: 317 without guessing, 494 with the guessers alone, 558 when they follow the person, 840 if every guess were right. Right: words missing from the standard list are guessed right 0% of the time before they come up, 51% after once, 63% after twice and 68% after three or more times](docs/images/people.png)

- **It is this person's list that helps.** Their own list makes the chip 1.4% faster than a fixed list. A stranger's list gives 0.1%.
  Nearly all of it comes from the words of the current chat; the person's earlier chats add 0.2%.
- **It picks up new words.** Words missing from the standard list are never guessed at first. After coming up once they are guessed right
  51% of the time, and after three times 68%.
- **Most of the gain from adapting is copying.** Repeating what followed the same words earlier in the text gives far more than the
  list. Together with a small table that decides when to look two words ahead, adapting adds 13% to the guessers alone.
- **What did not work:** one set of guessers for each kind of work, a trained memory of the person, and training while serving
  (0.2%). The [log](docs/v2/workload-guessers/LOG.md) has all of it.

The host does the adapting, not the FPGA, and the guessers' weights do not change while it runs.

## Against a GPU

Guessing is part of this design, so it counts here. With it, the card writes **1.42×** as many tokens/s as an NVIDIA GeForce RTX 5070 Ti
Laptop on the usual texts, and **1.23×** as many on the new prompts (both from 26 December). The GPU has about 2.6 times the memory bandwidth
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
5. **One program for every request.** The card is loaded once, in 4 seconds. After that each chat keeps its place in memory, so a new
   turn only reads the new message ([ADR-0028](docs/adr/0028-resident-program.md)).
6. **A byte cache.** The model's memory of the text is stored in bytes, so a past token costs little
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
| [and a third lane with a second guesser](docs/v2/evidence/three-lanes-20261226/README.md) | 667.5 |
| [and better guessers, and less waiting between steps](docs/v2/evidence/resident-20261229/README.md) | **674.1** |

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
- **The real conversations are replayed**, with at most 160 tokens an answer. Nobody typed them to the card. The longer chats
  are by simulated people.
- **Long texts slow it down.** A prompt and its answer can hold 4,096 tokens together. Speed falls to 387 tokens/s at 1,024 tokens
  of context, 315 at 2,048 and 182 near the limit ([details](docs/v2/evidence/following-guessers-20261229/README.md)).
- **Long prompts start slowly**, 1 to 2 ms a token, because prompts are read three tokens at a time.
- **The gain depends on the text.** Over the 42 texts it ranged from 1.36× to 2.47× on 26 December.
- **Training the guessers longer has levelled off.** Averaging five trained pairs gave another 0.3%.
- Only the energy of the FPGA's core is measured, not that of the memory, board or host.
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

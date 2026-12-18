# MalleableAI-FPGA

An FPGA accelerator for running small language models, built from scratch: my own RTL, a
compiler that turns a Llama-style decoder into a stream of hardware commands, and a
datapath that the compiler configures at run time. The deployment target is an AWS EC2 F2
instance (AMD Virtex UltraScale+ VU47P with HBM).

## Why

Generating text one token at a time is limited by memory traffic more than by arithmetic:
every new token rereads all of the model's weights. I wanted to understand that bottleneck
at the hardware level, so the design is built around streaming weights efficiently rather
than around a large multiply array. The longer-term question is whether one FPGA design can
reshape itself around each model instead of forcing every model through one fixed
datapath.

## Results (RTL simulation)

Nothing has run on an FPGA yet. All numbers below are Verilator simulation cycles, with no
clock rate assumed.

- **A complete decoder runs bit-exact.** The compiler lowers a full Llama-style
  grouped-query-attention decoder (embedding, RMSNorm, RoPE, attention, SwiGLU, KV cache,
  LM head, argmax), and the RTL matches the host reference at every observed tensor, under
  randomised AXI back-pressure.
- **5.4× faster to the first token and 3.3× faster per decoded token** than the earlier
  design, which staged weights through scratch memory. The gain comes from a wide AXI
  weight-streaming engine, fused row-scale restoration, and sharing one weight pass across
  up to 4 prompt tokens.
- **77% less scratch memory** (48,060 → 11,143 words), and **84% fewer decode cycles when
  memory is the bottleneck** (257,273 → 41,799).
- **The INT8 format costs almost no accuracy.** Against the floating-point model, the
  integer contract agrees on 97.25% of next tokens with 0.12% worse negative
  log-likelihood (Stories260K, 2,799 positions).

| Weight path | Scratch words | Time to first token (cycles) | Decode cycles / token | Decode under memory pressure |
| --- | ---: | ---: | ---: | ---: |
| Staged through scratch (earlier design) | 48,060 | 777,875 | 96,671 | 257,273 |
| Wide-port streaming | 7,100 | 260,073 | 36,076 | 56,783 |
| + fused row-scale restoration | 6,076 | 205,729 | 29,282 | 42,145 |
| + 4-token prefill batching (current) | 11,143 | 143,500 | 28,874 | 41,799 |

Setup: Stories260K shape (5 layers, d=64, 8 query / 4 KV heads, vocab 512), synthetic
weights, 8-token prompt plus 4 decoded tokens, 4 vector lanes. Every row is bit-exact
against the host reference. Source:
[results.json](docs/v2/evidence/scratch-banking-20261203/results.json).

These numbers include exact pipelined dividers that replaced combinational ones. They cost
about 10% in decode cycles, but Vivado had placed the old dividers on a 75 ns path, so they
should allow a much faster clock. That clock gain has not been measured yet.

## In progress: a real model, Qwen3-0.6B

This work is on the branch
[`claude/sequence-state-engine-plan`](https://github.com/dhruvauppaluri/MalleableAI-FPGA/tree/claude/sequence-state-engine-plan)
and is not merged into `main` yet. Everything is still RTL simulation.

- **All 28 layers of Qwen3-0.6B run bit-exact.** With the real weights and the full
  151,936-token vocabulary, Verilator matched all 3,172,818 checked values against the host
  reference, through to the chosen token.
- **INT8 accuracy recovered with a correction pass.** The plain INT8 path failed its quality
  gate on Qwen3. Splitting each projection into two INT8 weight images agrees with floating
  point on 96.6% of next tokens (1,203 of 1,245) with no measurable loss in likelihood, at
  the cost of about 36% more weight memory.
- **The KV cache moved off chip.** A new sequence state engine keeps each layer's attention
  history in external memory and streams it into the attention unit. At 48 positions this
  cut decode from 7,058 to 4,266 cycles per token (13,896 to 4,743 under memory congestion),
  and narrow-port reads from 12,704 to 416 bytes per token, which no longer grow with
  context. Attention is verified up to 4,096 positions.
- **Serving features:** paged KV memory, shared prompt prefixes, up to eight speculative
  draft positions, one KV stream shared by up to eight query heads, and weights striped
  across 1–32 HBM ports.

Sources on the branch: [Qwen3 baseline](https://github.com/dhruvauppaluri/MalleableAI-FPGA/blob/claude/sequence-state-engine-plan/docs/v2/evidence/qwen3-q16/README.md),
[corrected path](https://github.com/dhruvauppaluri/MalleableAI-FPGA/blob/claude/sequence-state-engine-plan/docs/v2/evidence/qwen3-correction/README.md),
[project state](https://github.com/dhruvauppaluri/MalleableAI-FPGA/blob/claude/sequence-state-engine-plan/docs/v2/PROJECT_STATE.md).

## Status

| Done (in simulation) | Not done yet |
| --- | --- |
| Full decoder, bit-exact | Vivado synthesis and timing of the current design |
| Weight streaming, embedding gather, hardware counters | F2 shell and HBM integration |
| Banked block-RAM scratch memory | Tokens per second on a real board |
| Exact registered dividers | Qwen3 on `main` (in progress on a branch), LFM2, INT4 |

The design went through one major rewrite. Version 1 compiled four separate hardware
"personalities" around a vendored OpenTPU core. Version 2 replaced them with one
runtime-configured fabric ([ADR-0011](docs/adr/0011-retire-opentpu-use-v2-fabric.md)).
Version 1 is preserved at tag `v1-four-personality-baseline`.

## Layout

```text
rtl/controller/   command state machine, vector ops, fabric configuration
rtl/compute/      stream_gemv weight-streaming matrix engine
rtl/memory/       banked scratch memory, wide AXI stream reader, DMA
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
- [Architecture audit](docs/v2/AUDIT_20261130.md) and [design critique](docs/v2/DESIGN_CRITIQUE.md)
- [Integer decoder contract](docs/v2/SCALED_INTEGER_CONTRACT.md) and [numerical validation](docs/v2/NUMERICAL_VALIDATION.md)
- [Hardware counters](docs/v2/TELEMETRY.md)

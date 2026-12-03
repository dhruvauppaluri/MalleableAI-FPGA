# MalleableAI-FPGA

A transformer inference accelerator for FPGAs. It has its own RTL, a
compiler that lowers decoder models to a hardware command stream, and a
memory-first design for autoregressive decode. The deployment target is
AWS EC2 F2 (AMD Virtex UltraScale+ VU47P with HBM).

The project is now **V2**: one runtime-configured fabric instead of the
four separately compiled V1 "personalities". V1 used the vendored OpenTPU
core, which is retired ([ADR-0011](docs/adr/0011-retire-opentpu-use-v2-fabric.md)).
V1 is frozen at tag `v1-four-personality-baseline`, and its evidence stays
under `docs/evidence/` as history.

## What works today

Status labels: **simulated** means verified in RTL simulation. Nothing
has run on an FPGA yet.

| Capability | Status |
| --- | --- |
| Scale-preserving integer decoder contract ([ADR-0012](docs/adr/0012-scaled-integer-transformer-contract.md)): per-row INT8 weights, dynamic INT8 inputs, Q16 vectors | Host quality gate passed on a fresh Stories260K corpus: 97.25% next-token agreement, 0.12% NLL degradation over 2,799 positions |
| Compiler lowering of a complete Llama-style GQA decoder (embedding, RMSNorm, RoPE, attention, SwiGLU, residuals, LM head, argmax, KV cache) to hardware commands | **simulated**, bit-exact against the host reference at every observed tensor, under randomised AXI backpressure |
| Weight streaming: wide AXI read master (multiple bursts in flight) feeding `stream_gemv`, with lanes equal to stream bytes, fused row-scale restoration, and one weight pass shared by up to 4 prompt tokens | **simulated**, bit-exact; on an 8-token Stories260K-shaped run, 5.4× faster to first token and 3.3× faster per decode token than the staged path |
| Embedding row gather by on-device token id (`DMA_GATHER`) | **simulated** |
| Hardware counters with `COUNTER_SNAPSHOT` ([TELEMETRY.md](docs/v2/TELEMETRY.md)) | **simulated** |
| Vector lanes (`VECTOR_LANES`) for the division-free vector and attention loops | **simulated**, identical results at 1, 4 and 8 lanes |
| Exact registered division in the vector unit (no combinational wide divide): pipelined and sequential restoring dividers, `/127` by an exhaustively checked reciprocal | **simulated**, bit-exact on 3,000 random extreme-value cases plus all decoder fixtures; not yet re-synthesised in Vivado |
| Real Stories260K fixtures (archived commands and memory images) | **simulated**, replayed bit-exactly |
| Qwen3 / Qwen3.5 / LFM2 on the V2 path | **not supported** (head_dim 128, q/k-norm and vocabulary tiling are not implemented); `generate()` refuses them explicitly |
| INT4 on V2 | not implemented in the datapath; no accepted quality contract |
| Vivado synthesis, timing, resources, F2 shell/HBM integration, board tokens/s | **not done** |
| Learned (SSM) scheduling | not started; [the audit](docs/v2/AUDIT_20261130.md) explains why it waits for telemetry |

## Measured on the RTL (simulator cycles, no clock assumed)

Stories260K shape (d=64, 5 layers, 8 Q / 4 KV heads, vocab 512),
synthetic weights, 8-token prompt plus 4 decoded tokens, 4 vector lanes.
Every row is bit-exact against the host reference. Source:
[evidence/exact-division-20261203](docs/v2/evidence/exact-division-20261203/results.json).

| Weight path | Scratch words | Time to first token | Decode cycles/token | Decode under memory pressure |
| --- | ---: | ---: | ---: | ---: |
| DMA-staged through scratch (previous) | 48,060 | 777,875 | 96,671 | 257,273 |
| Wide-port streaming | 7,100 | 258,345 | 35,860 | 56,578 |
| + fused row-scale restoration | 6,076 | 204,001 | 29,067 | 42,005 |
| + 4-token prefill batching (current) | 11,143 | 144,622 | 29,067 | 41,953 |

These numbers include the exact pipelined dividers that replaced the
combinational ones (about +10% decode cycles and +18% time to first token
versus the earlier 26,356 and 122,934). Vivado had placed the old dividers
on a 75 ns path, so the cycle cost buys the clock rate; that gain is not
yet measured, because no post-change synthesis has been run.

Vector lanes (fused, batched): 1 lane gives 39,048 decode cycles/token,
4 lanes 29,067 and 8 lanes 27,406.

## Layout

```text
rtl/controller/   v2_axi_top (command FSM), scaled vector ops, fabric config
rtl/compute/      stream_gemv weight-streaming matrix engine
rtl/memory/       axi_stream_reader (wide), axi_word_dma (32-bit)
rtl/              verified dense INT8 MAC / dot product / accumulator / postprocess
compiler/         scaled_integer reference, scaled_decoder lowering, codegen (ISA)
sim/              testbenches, fixture generators, benchmarks
tests/            host unit tests
docs/v2/          architecture, audit, critique, contracts, evidence
```

## Running it

```sh
make test-rtl          # every RTL regression, including scaled and streaming decoders
make test-v2-stream    # streaming engine, gather, counters, streamed decoder fixtures
make verify            # tests + Verilator lint + Yosys structural synthesis
make build/scaled_checkpoint/Vv2_axi_top_tb
PYTHONPATH=. python3 sim/benchmark_stream.py build/scaled_checkpoint/Vv2_axi_top_tb out.json
```

Requires Icarus Verilog 12, Verilator 5, Yosys and Python 3 with NumPy.

## Documents

- [Project state](docs/v2/PROJECT_STATE.md) and [next steps](docs/v2/NEXT_STEPS.md)
- [Architecture audit](docs/v2/AUDIT_20261130.md) and [design critique](docs/v2/DESIGN_CRITIQUE.md)
- [Scaled integer contract](docs/v2/SCALED_INTEGER_CONTRACT.md) and [numerical validation](docs/v2/NUMERICAL_VALIDATION.md)
- [Dense INT8/INT32 numeric contract](docs/numeric-contract.md)
- [Agent handoff](docs/STATUS.md)

## Ground rules

- Simulation cycles are not FPGA throughput. Every number carries its
  provenance.
- Consumed held-out splits and V1 benchmark evidence are never rerun.
- Adaptive or learned control must beat the best fixed policy after
  counting its own overhead; otherwise the deterministic policy stays.
- No paid AWS action without explicit owner approval.

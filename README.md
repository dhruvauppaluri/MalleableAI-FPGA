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
| Banked scratch memory (one write port per bank, replicated read ports): block RAM with registered reads and a registered write port in the product build, and a product build without the legacy column GEMV and vector operations | **simulated**, bit-exact; +1.5% decode cycles for the read latency; Vivado on the pre-block-RAM design confirmed RAM inference and cut slack from -70.9 to -11.8 ns; block-RAM version not yet re-synthesised |
| Exact registered division in the vector unit (no combinational wide divide): pipelined and sequential restoring dividers, `/127` by an exhaustively checked reciprocal | **simulated**, bit-exact on 3,000 random extreme-value cases plus all decoder fixtures; not yet re-synthesised in Vivado |
| Real Stories260K fixtures (archived commands and memory images) | **simulated**, replayed bit-exactly |
| Head dimensions 16–128 and Qwen3-style per-head Q/K RMSNorm | **simulated**, bit-exact at head 16 and 128 (decoders and extreme-value sweeps) |
| Qwen3 / Qwen3.5 / LFM2 on the V2 path | **not supported** (half-split RoPE, vocabulary tiling past 65,535 rows and the STATE compute engines are not implemented); `generate()` refuses them explicitly |
| INT4 on V2 | not implemented in the datapath; no accepted quality contract |
| Sequence state engine ([ADR-0014](docs/adr/0014-sequence-state-engine-and-memory-lanes.md)): KV in external memory streamed into attention (`SEQ_CFG`/`SEQ_APPEND`/`SEQ_ATTEND`), FULL and sliding-window (WINDOW) layers, local/global decoders | **simulated**, bit-exact at head 4/8, 1–2 KV heads, attention up to 4,096 positions; decode at 48 positions 7,058 → 4,266 cycles per token, narrow reads 12,704 → 416 bytes per token |
| STATE slots (two copies, commit and rollback) for convolution and recurrent mixers | **simulated** in the engine; compute engines wait for [ADR-0015](docs/adr/0015-state-mode-numerics.md) |
| HBM lanes: weights and state striped over 1–32 ports, per-lane fabric, 512-bit AXI4 → 256-bit AXI3 adapter | **simulated**, bit-identical for 1–32 lanes |
| Standalone HBM bandwidth/latency benchmark ([plan](docs/v2/HBM_BENCHMARK.md)) | **simulated**; not run on F2 |
| Vivado synthesis, timing, resources, F2 shell/HBM integration, board tokens/s | **not done** |
| Learned (SSM) scheduling | not started; [the audit](docs/v2/AUDIT_20261130.md) explains why it waits for telemetry |

## Measured on the RTL (simulator cycles, no clock assumed)

Stories260K shape (d=64, 5 layers, 8 Q / 4 KV heads, vocab 512),
synthetic weights, 8-token prompt plus 4 decoded tokens, 4 vector lanes.
Every row is bit-exact against the host reference. Source:
[evidence/scratch-banking-20261203](docs/v2/evidence/scratch-banking-20261203/results.json).

| Weight path | Scratch words | Time to first token | Decode cycles/token | Decode under memory pressure |
| --- | ---: | ---: | ---: | ---: |
| DMA-staged through scratch (previous) | 48,060 | 777,875 | 96,671 | 257,273 |
| Wide-port streaming | 7,100 | 260,073 | 36,076 | 56,783 |
| + fused row-scale restoration | 6,076 | 205,729 | 29,282 | 42,145 |
| + 4-token prefill batching (current) | 11,143 | 143,500 | 28,874 | 41,799 |

These numbers include the exact pipelined dividers that replaced the
combinational ones (about +10% decode cycles and +18% time to first token
versus the earlier 26,356 and 122,934). Vivado had placed the old dividers
on a 75 ns path, so the cycle cost buys the clock rate; that gain is not
yet measured, because no post-change synthesis has been run.

Vector lanes (fused, batched): 1 lane gives 39,264 decode cycles/token,
4 lanes 29,283 and 8 lanes 27,622.

## Layout

```text
rtl/controller/   v2_axi_top (command FSM), scaled vector ops, fabric config
rtl/compute/      stream_gemv weight-streaming matrix engine
rtl/memory/       scratch_mem (banked), axi_stream_reader (wide), axi_word_dma (32-bit),
                  seq_state_engine, hbm_striped_reader, hbm_lane_fabric, axi_lane_adapter, hbm_bench
rtl/arith/        exact pipelined and sequential dividers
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
make test-v2-product   # the product build (LEGACY_OPS=0) and its rejection of legacy opcodes
make test-v2-arith     # exact dividers, fault ordering, random extreme-value vector ops
make verify            # tests + Verilator lint + Yosys structural synthesis
make build/scaled_checkpoint/Vv2_axi_top_tb
make build/scaled_legacy/Vv2_axi_top_tb   # staged baseline row only
PYTHONPATH=. python3 sim/benchmark_stream.py build/scaled_checkpoint/Vv2_axi_top_tb out.json --legacy build/scaled_legacy/Vv2_axi_top_tb
```

Requires Icarus Verilog 12, Verilator 5, Yosys and Python 3 with NumPy.

## Documents

- [Project state](docs/v2/PROJECT_STATE.md) and [next steps](docs/v2/NEXT_STEPS.md)
- [Sequence state engine plan](docs/v2/SEQUENCE_STATE_ENGINE_PLAN.md) and [HBM benchmark](docs/v2/HBM_BENCHMARK.md)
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

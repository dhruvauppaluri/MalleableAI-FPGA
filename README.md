# MalleableAI-FPGA V2

Runtime-adaptive **transformer** inference on FPGA: one compute fabric, compiler-managed
schedules, memory-aware execution, and a small learned cost model that is never trusted
for correctness.

This is not a general-purpose AI accelerator. It is not the dedicated Qwen
accelerator (that project stays independent). Qwen3 is a benchmark family here,
alongside Llama, Gemma, and Mistral-class graphs.

V1 (four compile-time personalities + dense INT8 foundation) is frozen as tag
`v1-four-personality-baseline`.

## Goals (priority order)

1. End-to-end inference latency
2. Decode tokens/s
3. Time to first token
4. Effective memory bandwidth and compute utilization
5. Numerical accuracy (hard constraint)
6. Hardware resource efficiency
7. Energy efficiency

Adaptive features must beat an equivalent fixed architecture after overhead. If a
deterministic policy wins, it stays the default.

## Current architecture

```text
compiler/     graph, fusion, tiling, analytical schedule, ISA descriptors
optimizer/    features, LUT policy, linear cost model, hysteresis
rtl/          verified INT8 compute + fabric config + ping-pong + telemetry + LUT
verification/ golden dense reference and legality checks
docs/v2/      living handoff for the next agent
```

The host compiler emits only legal `CONFIG_UPDATE` / `DMA_*` / `GEMM` / `GEMV` /
`ATTENTION` / `VECTOR_OP` / `SYNC` programs. The RTL controller commits fabric
fields at layer boundaries. Unused lanes are operand-isolated (zeros), not
clock-gated with extra clocks.

```sh
PYTHONPATH=. python -m compiler.cli --family llama --phase prefill --layers 2
make test
```

## What is implemented vs not

| Piece | Status |
| --- | --- |
| Phase 0 audit and V1 tag | done |
| Unified fabric registers (lanes, tile_log2, GEMM/GEMV, 1 column) | done, Icarus tested |
| Ping-pong scratchpad ownership | done, Icarus tested |
| Telemetry counters | done, Icarus tested |
| Deterministic scheduler LUT (RTL + Python) | done, tested |
| Analytical compiler for Qwen/Llama/Gemma/Mistral metadata | done, tested |
| Linear host cost model + hysteresis | done, synthetic labels |
| OpenTPU | **removed** (ADR-0011); V2 fabric is the architecture |
| Streaming attention / KV / SwiGLU | done (Icarus + host goldens) |
| INT8/INT4 greedy decode on fabric ops | done (host integer engine; not board RTL) |
| On-chip MLP scheduler | not done; LUT is the default |
| Physical FPGA tokens/s | unavailable |

Standalone schema-v3 quality evidence for three checkpoints remains historical
and must not be rerun. Those numbers are simulation RTL, not board speed.

## V1 compatibility

Named compact/balanced/compute/buffered profiles keep the same column/lane/FIFO
**sizes** as names of the unified fabric. `Personality.config()` now returns a
V2 `FabricConfig` view (ADR-0011), not an OpenTPU device. Frozen OpenTPU
quality/tape JSON under `docs/evidence/` is historical and is not regenerated.

Dense INT8/INT32 is `docs/numeric-contract.md`.

## Evidence (do not treat as physical FPGA)

- Standalone schema-v3 PASS (2026-09-30): Qwen3/Qwen3.5/LFM held-out ≥90% agreement.
- 30 fixed-tape RTL performance runs (2026-10-03): extra MXU columns save ~1–3%
  cycles; AXI stress costs ~80%. Memory delivery is the first-order bottleneck.
- Dense `make test-rtl` includes runtime fabric, ping-pong, telemetry, and LUT.

Handoff: [docs/STATUS.md](docs/STATUS.md), [docs/v2/PROJECT_STATE.md](docs/v2/PROJECT_STATE.md).
Work is on a feature branch; no automatic merge to `main`.

## V1 platform commands (still present)

The workbench compiles V2 fabric programs and runs integer greedy decode.
OpenTPU full-RTL generate is retired:

```sh
malleable-llm generate --model build/models/Qwen3-0.6B --prompt Hello
make verify-llm
```

Do not rerun consumed held-out splits or LFM’s ten benchmark indices. AWS, HBM,
and physical board programming remain excluded until Phase 12.

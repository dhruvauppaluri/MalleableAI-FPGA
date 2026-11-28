# V2 project state

Last updated: 2026-11-28 (America/Los_Angeles).

## Mission

Revamp MalleableAI-FPGA into a unified, runtime-adaptive transformer
accelerator with an analytical compiler and a host optimizer. Not the
dedicated Qwen accelerator.

## Current source

- Branch: `cursor/v2-phase0-unified-fabric-b45c`
- V1 freeze: tag `v1-four-personality-baseline` (`d5069b3`)
- Package version: 2.0.0

## Now in tree

- `compiler/`: family-agnostic graphs, fusion, prefetch, legal ISA, roofline
- `optimizer/`: LUT policy, linear cost model, hysteresis, dataset records
- `rtl/controller`: fabric decode, scheduler LUT
- `rtl/memory`: ping-pong exclusive ownership
- `rtl/telemetry`: freezeable counters
- Dense top: kind-7 tile_log2 / exec_mode / columns with boundary commit
- Tests: `tests/test_v2.py` plus new Icarus benches

## Still true (limitations)

- OpenTPU compact/balanced/compute/buffered still rebuild Verilator.
- No streaming-attention RTL, no on-chip MLP, no new LLM quality runs.
- Analytical/LUT costs are not board tokens/s.

## Next

Phase 2: measure overlap/bytes-per-token on a frozen tape; then attempt one
OpenTPU image with legal masks or document why it cannot be bit-exact.

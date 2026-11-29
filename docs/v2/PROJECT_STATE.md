# V2 project state

Last updated: 2026-11-28 (America/Los_Angeles).

## Mission

Unified runtime-adaptive transformer fabric. OpenTPU is not in the product
(ADR-0011). Not the dedicated Qwen accelerator.

## Current source

- Branch: `cursor/v2-phase0-unified-fabric-b45c`
- V1 freeze: tag `v1-four-personality-baseline` (`d5069b3`)
- Package version: 2.0.0
- Execution: `compiler/` + `rtl/` + `optimizer/` + `malleable.llm.fabric_execute`

## Plan execution

Phases 0–11 in-repo. Phase 12 unavailable (no Quartus). OpenTPU tree deleted.
`Personality.config()` is a fabric profile. `generate()` compiles a legal V2
program and runs INT8/INT4 greedy decode (RMSNorm, RoPE, streaming attention,
append-only KV, SwiGLU, contract-0.2 GEMM). Not board tokens/s. Not held-out
quality evidence.

## Next (not in this agent)

Board bring-up when Quartus exists. Do not re-vendor OpenTPU.

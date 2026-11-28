# V2 project state

Last updated: 2026-11-28 (America/Los_Angeles).

## Mission

Unified runtime-adaptive transformer fabric. **OpenTPU is not in the product**
(ADR-0011). Not the dedicated Qwen accelerator.

## Current source

- Branch: `cursor/v2-phase0-unified-fabric-b45c`
- V1 freeze: tag `v1-four-personality-baseline` (`d5069b3`)
- Package version: 2.0.0
- Execution: `compiler/` + `rtl/` + `optimizer/`

## Plan execution

Phases 0–11 in-repo. Phase 12 unavailable (no Quartus). OpenTPU tree deleted.
`Personality.config()` returns a fabric device view. Generate compiles a legal
V2 schedule; it does not claim OpenTPU greedy decode.

## Next

Lower checkpoint weights onto the V2 ISA for real decode. Board bring-up when
Quartus exists. Do not re-vendor OpenTPU.

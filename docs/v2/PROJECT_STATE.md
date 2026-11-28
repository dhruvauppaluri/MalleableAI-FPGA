# V2 project state

Last updated: 2026-11-28 (America/Los_Angeles).

## Mission

Unified runtime-adaptive transformer fabric. Not the dedicated Qwen accelerator.

## Current source

- Branch: `cursor/v2-phase0-unified-fabric-b45c`
- V1 freeze: tag `v1-four-personality-baseline` (`d5069b3`)
- Package version: 2.0.0

## Plan execution (in-repo)

Phases 0–11 have in-repo artifacts and tests. Phase 12 is unavailable (no
Quartus/board). Phase 9 speculative decode is gated **off** because frozen
tapes are memory-bound. OpenTPU runtime masks remain illegal (ADR-0010).
V1 `Personality.config()` unchanged. No held-out/LFM reruns. No board tokens/s.

See `docs/v2/architecture_comparison.md` and `docs/v2/physical_fpga.md`.

## Next (outside this plan close-out)

Board bring-up if Quartus exists; a real OpenTPU DMA double-buffer only with
new RTL + identity ADR; Qwen INT4 only after a new validation (not held-out
replay).

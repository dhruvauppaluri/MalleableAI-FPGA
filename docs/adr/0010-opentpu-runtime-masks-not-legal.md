# ADR-0010: OpenTPU runtime column/lane masks are not bit-exact

**Status:** Accepted  
**Date:** 2026-11-28  
**Deciders:** V2 continuation

## Context

V2 wants one fabric image that emulates compact/balanced/buffered by masking
columns and lanes. The pinned OpenTPU MXU, ACT RAM, TMEM drain, and chunk FIFO
are Verilog parameters (`MCOLS`, `LANES`, `FIFO_DEPTH`). Host
`ConfigMismatch` rejects `OTPU_MCOLS` / `OTPU_LANES` that disagree with the
bitstream VERSION register. Frozen 2026-10-03 tapes are bit-exact DRAM/TMEM
traces for those compile-time sizes.

`Personality.config()` must keep emitting the historical sizes (ADR-0009).

## Decision

Do **not** claim that a compute-sized OpenTPU image can legally mask down to
compact/balanced/buffered while remaining bit-exact with frozen tapes.

Runtime adaptation on OpenTPU therefore stays a compile-time rebuild until a
future, separately verified RTL change exists. The dense top's kind-7 lane
word is a different datapath and does not substitute for MXU masks.

`compiler/opentpu_masks.py` encodes the refusal so tests fail if someone
marks a mask legal without changing this ADR.

## Consequences

- V2 profiles remain names, not OpenTPU CSRs.
- Phase 1 "one image, legal masks" is a documented fail on pinned OpenTPU.
- Performance work proceeds on DMA overlap and transformer engines instead of
  fake personality switching.

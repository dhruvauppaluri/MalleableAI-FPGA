# ADR-0008: Runtime-adaptive unified fabric on the dense datapath

**Status:** Accepted for Phase 1 of MalleableAI-FPGA V2  
**Date:** 2026-11-28  
**Deciders:** V2 continuation

## Context

V1 LLM execution selects one of four compile-time OpenTPU personalities
(compact, balanced, compute, buffered). Changing personality rebuilds the
simulator and is not a legal in-flight hardware reconfiguration. The independent
dense accelerator already has an idle-only `active_lanes` control.

V2 requires a single fabric that can change legal execution parameters without
bitstream reload, global reset, FIFO wipe, or activation-bank invalidation.

## Decision

Keep the verified INT8 MAC / dot-product / postprocess numeric contract
unchanged. Extend `malleable_accelerator_top` so kinds 6 and 7 write a pending
lane count that commits only while idle or at a completed-layer boundary.

- Kind 6 remains the historical 16-bit active-lane write.
- Kind 7 is a unified fabric word: bits [7:0] are active lanes; bits [31:8]
  are reserved and must be zero. Future columns, tile, dataflow, and precision
  fields occupy those reserved bits only after a follow-on ADR.
- Unused physical lanes stay operand-isolated (zero operands). No extra clocks
  and no assumed power gating.
- Descriptor, weight, activation, and parameter programming remain idle-only.

OpenTPU personalities are not merged in this change. They remain a compile-time
uarch table until a later phase can mask columns/lanes inside a single built
MXU/VPU without violating the pinned ISA numeric boundary.

## Consequences

- Existing idle lane programming and host tests continue to work.
- Mid-tile lane changes are impossible; tests prove layer-boundary commits.
- Illegal busy writes raise `config_error` and leave committed lanes unchanged.
- This does not yet provide GEMM/GEMV mode, DMA prefetch, or LLM-runtime
  personality switching.

# ADR-0009: Unified fabric word, compiler ISA, and V1 profile compatibility

**Status:** Accepted  
**Date:** 2026-11-28  
**Deciders:** V2 continuation

## Context

ADR-0008 reserved kind-7 bits [31:8]. The V2 plan needs tile size, execution
mode, and column fields, plus a host compiler that emits legal schedules for
multiple transformer families. OpenTPU personalities remain compile-time
parameters; changing their `device_config` would invalidate frozen quality
and benchmark identities.

## Decision

1. Kind 7 encoding (dense top):

   | Bits | Field | Legal values on this datapath |
   | --- | --- | --- |
   | [7:0] | active_lanes | 1..LANES |
   | [11:8] | tile_log2 | 0 = tile width equals active_lanes; else min(active_lanes, 2^n) |
   | [15:12] | exec_mode | 0 dense/GEMM-style, 1 GEMV |
   | [23:16] | active_columns | 0 or 1 (0 means 1). This engine has one reduction column. |
   | [31:24] | reserved | must be 0 |

   Fields still commit only idle or at a layer boundary.

2. Host packages `compiler/` and `optimizer/` own scheduling and learned
   cost models. They must not write illegal RTL configs. The deterministic
   analytical scheduler is the default.

3. V1 names compact/balanced/compute/buffered become **named profiles** of
   one logical fabric. `Personality.config()` still builds the historical
   OpenTPU uarch so quality IDs do not change. Runtime MXU masking is a
   later, measured step.

4. New RTL under `rtl/memory`, `rtl/telemetry`, and `rtl/controller` is
   additive. Verified MAC/dot-product sources stay in `rtl/` and keep the
   numeric contract.

## Consequences

- Kind-7 writes with nonzero [31:8] that were previously errors may now be
  legal if they decode to supported tile/mode/column fields.
- Compiler graphs are architecture-family metadata, not Qwen-hardcoded RTL.
- Learned models may only rank legal analytical candidates.

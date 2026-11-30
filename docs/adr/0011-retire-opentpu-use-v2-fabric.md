# ADR-0011: Retire OpenTPU; Malleable V2 fabric is the architecture

**Status:** Accepted  
**Date:** 2026-11-28  
**Deciders:** V2 continuation (user: remove OpenTPU, use our own architecture)

## Context

V1 LLM execution was pinned OpenTPU (`third_party/opentpu`): compile-time
personalities, FP32/block-quant ISA, Verilator MXU. V2 already owns compiler,
optimizer, dense INT8 RTL, streaming attention, KV, and fabric kind-7.
ADR-0010 recorded that OpenTPU cannot legally mask personalities at runtime.
The user directed a cutover to the Malleable fabric instead of waiting on
OpenTPU MXU changes.

Frozen 2026-09-30 quality and 2026-10-03 tapes remain historical OpenTPU
evidence. They are not rerun and are not V2 fabric measurements.

## Decision

1. Delete `third_party/opentpu` from this branch. No `import opentpu`.
2. `Personality.config()` returns a V2 `FabricConfig` view (named profile of
   the unified envelope). It does not call `opentpu.llm.qwen3.device_config`.
3. Numeric contract for new execution is dense INT8/INT32
   (`docs/numeric-contract.md`) plus V2 integer vector/attention ops. The
   string `opentpu-isa-v1-fp32-rne-ftz-block-quantized` stays only inside
   historical evidence files.
4. Generate/inspect compile family-agnostic graphs through `compiler/`.
   Full-checkpoint greedy decode is **not** claimed as fabric RTL until
   weights are lowered onto that ISA.
5. Quality, CUDA, and OpenTPU-ISA checker tests are retired with the backend.
   V1 evidence under `docs/evidence/` is preserved and must not be regenerated
   via OpenTPU.

## Consequences

- `make test-upstream` is removed. `verify-llm` no longer runs OpenTPU pytest.
- Compact/balanced/compute/buffered remain **names** of legal fabric subsets,
  not four Verilator images.
- Kind-7 on the dense top still encodes 0/1 columns; wider profiles stay
  compiler/optimizer configuration of the unified envelope.

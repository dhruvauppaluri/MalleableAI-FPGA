# Prioritized fixes

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Immediate release blocker — 2026-11-29

P0: repair scale propagation in the actual RTL numerical contract. First specify per-row weight scales, activation scales, rounding/saturation, residual alignment and attention normalization in an ADR; preserve the existing contract as an explicit compatibility mode. Validate intermediate tensors, then fresh pretrained next-token/NLL and multi-token divergence. Current Stories260K gate fails; floating-vector diagnostics cannot clear it. Fractional-weight packing is already corrected with regression coverage. Defer learned control and board performance claims until numerical acceptance.


1. **P0 · Put the verified decoder on a physically viable memory design.**
   Separate the matrix operand banks and KV access paths, add registered
   readers, and map them to the intended RAM primitives. Confirm resource
   and timing feasibility before clock-based speed extrapolation.
2. **P0 · Run a supported pretrained decoder through RTL.** Extend the
   four-element attention-head and packed tensor contracts, add wider or
   tiled vocabulary handling, and execute the normal checkpoint/board
   path. The two-layer synthetic program is already bit-exact.
3. **P1 · Extend prefill and memory throughput.** The GEMM instruction
   reuses a matrix across activation vectors. The graph compiler still
   walks prompt tokens serially. Use legal batched projections, measured
   attention reuse, and the mapped memory controller to reduce TTFT.
4. **P1 · Close numerical quality and verification.** Evaluate a fresh
   pretrained split, measure quantization and probability approximation
   effects, and extend bounded DMA checks to full engine ownership,
   latency and progress properties.
5. **P2 · Reassess runtime adaptation after deployment.** The temporal
   study yielded no cycle advantage over fixed or offline autotuned
   eight columns. Keep its telemetry and study harness, and defer an
   on-chip implementation until there is measured headroom.

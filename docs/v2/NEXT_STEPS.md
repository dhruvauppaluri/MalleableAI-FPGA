# V2 next steps

## Revised first priority — 2026-11-29

Close the failing pretrained numerical gate before deployment: specify and implement scale propagation in RTL, compare intermediate tensors and evaluate fresh checkpoint data. Head8 support and fractional-weight packing are now implemented. AWS F2 is the intended user-run measurement platform; its shell integration, physical memory mapping and Vivado timing remain open. Earlier Cyclone V work below is historical target-specific work, not F2 signoff.


1. Map and time the scratchpad and math pipelines against the Cyclone V
   memory and resource budget. Verify reads and writes under AXI
   backpressure in the mapped implementation.
2. Extend decoder lowering to pretrained model dimensions, including
   wider heads, tiled vocabulary and larger KV allocation. Schedule
   prompt projections using GEMM where dependencies permit.
3. Verify a device-side instruction feeder and host/board transport.
   Measure deployment clock, memory service, time to first token and
   decode throughput with an actual checkpoint.
4. Measure fresh pretrained quality before changing quantization or
   softmax semantics. Keep historical quality evidence immutable.
5. Keep the strongest deterministic scheduler as the default. Revisit
   recurrent control only when hardware traces demonstrate actionable
   variation at the same numerical quality.

Use [the prioritized fixes](PRIORITIZED_FIXES.md) for the remaining gates.

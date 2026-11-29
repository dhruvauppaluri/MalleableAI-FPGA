# Prioritized fixes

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

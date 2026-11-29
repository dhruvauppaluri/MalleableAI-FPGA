# Prioritized fixes

1. **P0 • Execute the compiler's transformer graph.** The AXI vocabulary projection
   and greedy selector are verified. Add executable tensor layout and lowering,
   device-side sequencing and operators. Require two layers, four prefill
   tokens and four decode steps with exact integer intermediates, KV and IDs.
2. **P0 • Expose and reduce actual memory stalls.** The AXI slice now
   measures overlap and blocks conflicting ranges. Map scratch banking,
   add transformer traffic telemetry, and extend randomized and formal
   checks for conservation and ownership.
3. **P1 • Qualify physical column and lane scaling.** The GEMV fixture
   verifies 1/2/4/8 independent columns with 16 lanes. Map the datapath
   and scratch to device resources and add GEMM and integrated vectors.
4. **P1 • Protect numerical validity.** Extend bit-exact coverage to
   requantization and vector operations in the integrated path. Measure
   layer and generation effects of approximation and INT4 using fresh data.
5. **P2 • Compare scheduling policies.** Establish matched deterministic
   baselines on integrated RTL, then attempt learned scheduling if telemetry
   replay works and runtime cost can be measured. Evaluate net latency.
6. **P2 • Close physical implementation.** Run preliminary synthesis then
   fit and timing with the intended memory controller. Board throughput
   depends on a deployed clock and hardware measurements.

Verified repairs include preserving committed lanes on a rejected idle
write, preserving live values in compiler graph fusion, and adding the
compiler/RTL vocabulary projection with AXI prefetch and greedy selection. Pending compiler and RTL
transformer execution is tracked separately from these changes.

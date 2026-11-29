# Prioritized fixes

1. **P0 • Execute the compiler's transformer graph.** The compiled serial
   AXI/GEMV slice is verified. Add executable tensor layout and lowering,
   device-side sequencing and operators. Require two layers, four prefill
   tokens and four decode steps with exact integer intermediates, KV and IDs.
2. **P0 • Expose and reduce actual memory stalls.** Add AXI-backed bank
   ownership, asynchronous prefetch, tagged dependencies and overlap
   counters. Use randomized and formal checks for conservation and ownership,
   then compare serial and buffered cycles on identical transfers.
3. **P1 • Implement physical columns and vector capacity.** Establish width
   scaling, independent reductions, safe commit boundaries, and scheduler
   capability negotiation. Synthesize and check that operand delivery can
   sustain the MAC issue rate.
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
serial compiler/RTL hardware command path. Pending compiler and RTL
transformer execution is tracked separately from these changes.

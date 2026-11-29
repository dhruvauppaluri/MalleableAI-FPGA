# V2 project state

Last updated 2026-11-29.

- Integration branch `v2/pr13-verified-integration` starts at PR #13 head `0b8fab5`.
- V1 remains frozen at tag `v1-four-personality-baseline`.
- INT8/INT4 `generate()` executes token steps on the host.
- The separate hardware v1 top passes a compiler-encoded AXI/GEMV round trip.
- The full compiler-to-RTL transformer path, concurrent prefetch, physical
  matrix-column scaling, scheduler comparison, and board results are pending.

See [the audit](PR13_CRITICAL_AUDIT.md), [the fix order](PRIORITIZED_FIXES.md),
and [measured experiments](PERFORMANCE_EXPERIMENTS.md).

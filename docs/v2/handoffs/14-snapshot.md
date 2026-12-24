# Installment 14 · Direct STATE snapshots

Use `source.snapshot(destination)` for a single SEQ_COPY. Passing a local
scratch offset still generates READ, WRITE and COMMIT. The direct path
streams a beat at a time into a clean, disjoint shadow and publishes only
after the final successful B response. It copies committed data even if
the source holds a separate speculative update. See the
[contract](../SCALED_INTEGER_CONTRACT.md#direct-state-snapshot).

Run `make test-host test-v2-slots test-v2-paged-attention PYTHON=.venv/bin/python`.
The fixture alternates direct snapshots with explicit transfers, checks
the old and new committed values, and protects the final partial beat of
both destination banks with random guards. Seven negative cases include
a fault on the second read and a rejected write, checking publication.
The preceding shared prefix design also completed six generic Yosys checks.

All 137 host tests and 23 directed checks passed. The STATE fixture matched
1,592 words over 18 checkpoints for 1, 2, 4, 8 and 32 lanes.

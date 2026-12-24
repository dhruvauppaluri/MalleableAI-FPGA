# 10 · Physical blocks through the decoder

The sequence engine now translates FULL and WINDOW KV accesses using a
host-seeded FIFO and per-sequence block tables. The [command contract](../SCALED_INTEGER_CONTRACT.md#physical-blocks-and-sequence-ownership)
defines seed, open, close, range checks and the compiler's optional
`seq_block_order`. Existing schedules keep sequence zero and their original layout.

Run `make -j2 test-v2-paged-attention PYTHON=.venv/bin/python`. The
[results](../evidence/paged-attention/summary.txt) show one HBM lane
followed by 32 lanes with local addresses. Both configurations passed
the following checks under stalls.

- Two interleaved sequences used six noncontiguous physical IDs across
  three layers, two KV heads and paired queries. The test closed and
  reopened one ID while the other stayed live. It matched 21,024 words
  including full K/V pools and untouched canaries across 153 steps.
- The compiled two-layer decoder used physical IDs 3, 0 and 2. A prompt
  of 64 tokens plus five greedy feedback tokens crossed two block
  boundaries. All 6,373 reference words matched across 21 synchronizations.
- Eighteen malformed commands halted without sequence memory traffic.
  Cases include duplicate seeds, invalid owners, stale reads, append
  gaps, insufficient capacity, overlapping K/V regions and address wrap.

Host tests passed 134 cases. Generic Yosys checks passed six configurations.
The full regression was launched separately. These are simulator results.

The decoder reserves its blocks on open. Its mapping serves resident
sequences only. The standalone eight-slice manager still owns the
speculative tail, prefix sharing and DDR experiments. Next connect those
semantics to the decoder and verify that rollback preserves a wrapped
window. STATE slots remain separately addressed.

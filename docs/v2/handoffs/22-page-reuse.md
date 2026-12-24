# 22 · Cross-owner page reuse

Run `make test-v2-paged-attention PYTHON=.venv/bin/python`. Seed 20261217
permutes six physical blocks, interleaves two live owners and varies close
order. Reverse reopen order forces the owners to exchange blocks twice.
The independent dense histories restart on each open. The physical oracle
retains untouched words, including stale data and guard values, across opens.

The direct and 32-lane runs each matched 22,464 words over 257 positions
with stall mode 3. The fixture exercises FULL and windows of 45 and 6,
including ring wrap, different history lengths and paired queries.
This complements the directed prefix, error, draft and prefetch cases.

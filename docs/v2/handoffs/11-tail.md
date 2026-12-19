# Installment 11 · Paged speculative attention

The FIFO now stages up to eight draft K/V pairs per layer. Attention reads
the retained committed span followed by draft RAM. A sliding window can
wrap repeatedly without destroying the history needed on rejection.
See the [command contract](../SCALED_INTEGER_CONTRACT.md#paged-speculative-history).

Run `make test-host test-v2-paged-attention test-v2-slots PYTHON=.venv/bin/python`.
All 135 host tests and 16 directed RTL checks passed. Both one and 32 lanes
matched 15,936 reference words across 115 checkpoints with stalls. The test
interleaves two owners across FULL and windows of six and 36 positions,
checks backing memory and exercises workspace reuse. Ten invalid command
cases per configuration check that drafts produced no backing writes.
The earlier vector regression completed with 165 passes. The new full
regression is running separately.

At default parameters the draft RAM alone requires 2 MiB. Vivado placement
and clock rate remain unknown. Commit failure requires history recovery.
The next integration step is translating prefetch addresses through the table.

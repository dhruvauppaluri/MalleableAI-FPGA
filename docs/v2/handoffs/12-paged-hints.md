# Installment 12 · Translated FULL key hints

Enable both seq_block_order and seq_prefetch for a paged decoder. Dispatch
translates the first block, limits reads to published positions and rejects
unopened IDs, draft-only histories and contiguous aliases. See the
[contract](../SCALED_INTEGER_CONTRACT.md#sequence-key-prefetch).

Run `make test-host test-v2-paged-attention PYTHON=.venv/bin/python`.
All 136 host tests and 12 RTL cases passed. Each lane configuration
replayed 156 beats across 20 requests. The 64-prompt, five-decode synthetic
fixture matched all 6,373 reference words with hints disabled and enabled.

| Lanes | Baseline cycles | Hint cycles | Baseline starved | Hint starved |
| --- | ---: | ---: | ---: | ---: |
| 1 | 180384 | 179949 | 5112 | 4732 |
| 32 | 204904 | 204412 | 21732 | 21314 |

Sum TOKEN cycles under stall mode 3. Both paths read 6,798 sequence beats.
These are simulator totals for a two-layer workload. FPGA throughput
requires clock closure and a hardware run. The previous draft engine
passed all six generic Yosys checks. Full RTL regressions are tracked
separately. Shared prefixes and spill remain open.

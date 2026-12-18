# 06 · Full Qwen3 prefetch comparison

The corrected compact tied Qwen3-0.6B simulation used 28 layers, four
prompt tokens, one feedback step and 128-byte streams. Both variants
matched 5,288,030 reference words. The [audit](../evidence/seq-prefetch/qwen-audit.txt)
checks that memory and expected outputs have identical SHA-256 hashes.
It validates every command tag before removing the position byte and
comparing all other fields after dropping the 27 hints.

| Simulator counter | Default | Prefetch |
|---|---:|---:|
| Prefill cycles | 31,722,553 | 31,722,553 |
| Decode cycles | 19,593,461 | 19,593,461 |
| Sequence wait cycles | 22,345 | 21,828 |
| Sequence read beats | 26,880 | 26,880 |
| Sequence write beats | 8,960 | 8,960 |
| Decode AXI stalls | 1,149,632 | 1,149,666 |

The [counters](../evidence/seq-prefetch/qwen-counters.txt) show 845 cycles
of overlap. Attention wait fell 2.31% without moving the end-to-end cycle
count. Keep hints opt-in. No measured board tokens per second are available.

To reproduce, set QWEN_CHECKPOINT to the local snapshot directory and run
from the repository root. Allow space for two 3 GB fixtures.

```sh
set -e
mkdir -p build
export QWEN_CHECKPOINT
make test-v2-qwen-wide PYTHON=.venv/bin/python BUILD_DIR=build/cold QWEN_FLAGS= >build/cold.log 2>&1
make test-v2-qwen-wide PYTHON=.venv/bin/python BUILD_DIR=build/warm QWEN_FLAGS=--seq-prefetch >build/warm.log 2>&1
.venv/bin/python -m sim.qwen_prefetch_check build/cold/wide_full/decoder build/warm/wide_full/decoder build/cold.log build/warm.log
```

The recorded comparison reused the existing cold fixture and ran both
through one freshly built simulator with stall mode 3. No evaluation split
was consumed. The second full test-rtl run exited zero with 160 PASS
records, including the delayed-B adapter case. The host suite passed 130
tests. Next target arithmetic latency and sequence address translation.

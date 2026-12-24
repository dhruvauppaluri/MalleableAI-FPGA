# 09 · Full Qwen3 vector result

A fresh build of 4508186 reproduced the development run's counters and
matched all 5,288,030 reference words. All rows use the same corrected
28-layer Qwen3-0.6B fixture with four prompt tokens and one feedback
position, four vector lanes, 128-byte streams and stall mode 3.

| Implementation | Prefill cycles | Decode cycles |
|---|---:|---:|
| [Restoring](../evidence/seq-prefetch/qwen-counters.txt) | 31,722,553 | 19,593,461 |
| [Scalar reciprocal](../evidence/vector-outputs/qwen-scalar.txt) | 31,617,115 | 19,570,023 |
| [Vector reciprocal](../evidence/vector-outputs/qwen-vector.txt) | 28,341,211 | 18,748,377 |

The vector version used 10.66% fewer prefill cycles and 4.31% fewer
decode cycles than the restoring version. Sequence reads and writes
stayed at 26,880 and 8,960 beats. Decode AXI stalls increased from
1,149,632 to 1,152,374. No FPGA clock or board throughput is established.

Run `make test-v2-qwen-wide PYTHON=.venv/bin/python QWEN_FLAGS=` with
QWEN_CHECKPOINT set to the pinned local snapshot. To reuse an existing
wide fixture, build the wide_full simulator and supply
`+decoder=path/to/decoder +stall_mode=3`. The independent
`make test-v2-local` run exited successfully with 24 PASS records.
The longer Icarus regression is still running. Next test physical block
translation and interleaved sequence ownership through the command port.

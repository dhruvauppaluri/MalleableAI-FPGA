# Performance experiments

## Corrected nonzero-fixture rerun — 2026-11-29

The fractional-weight fix exposed degenerate zero-weight inputs in prior synthetic experiments. Preserve old results as historical, not quality evidence. The 36-case memory study was rerun on clean commit f8b591bc1bf136166b1c78904e41e59dc3e61ea5, Icarus 12. Full provenance and per-position cycles are in [results](evidence/checkpoint-20261129/nonzero_memory_results.json).

For width16, four prompt positions, four decode steps, eight columns, nominal memory: stream/prefetch/resident decode cycles are 9100/8828/3680; TTFT cycles 8329/8057/4663. Under stall mode3 decode cycles are 21069/20642/4097. These are tiny synthetic RTL measurements with a 32-bit single-outstanding mock AXI interface. They establish neither pretrained quality nor physical Fmax/tokens per second. The learned-scheduler study has not been rerun after this correction.


Run `make test-v2-axi` with Icarus Verilog 12.0 from
`v2/pr13-verified-integration` based on `0b8fab5`. The synthetic fixture is
one 2 × 5 INT8 GEMV producing two INT32 outputs. It uses a deterministic
AXI stall stream seeded with `0x100c080b` and deliberately crosses page
boundaries on load and store. The test waits three cycles with completion
backpressured for each command.

| Measurement | Result | Provenance |
| --- | ---: | --- |
| Six-command round trip at three active lanes | 85 cycles | Icarus, includes benchmark driver and completion backpressure |
| GEMV command at one active lane | 30 cycles | Icarus, same dot products and completion backpressure |
| GEMV command at three active lanes | 18 cycles | Icarus, same dot products and completion backpressure |
| External memory transfer | 24 bytes read, 8 bytes written | AXI handshake scoreboard |
| Arithmetic | Exact +15 and -15 at both lane counts | Independent expected outputs in the testbench |

This is a 40% cycle reduction for the measured GEMV command. The clock
period in the bench is a simulation setting. Fmax, token speed, model
quality, memory bandwidth utilization on a board, and resource use cannot
be derived from these numbers. The next comparison uses matching graph,
shape, quantization, configuration, and memory traces across full prefill
and decode. Keep V1 archival, V2 projected, RTL measured, synthesis, and
physical rows marked by provenance.

## Column scaling and prefetch

A second fixture lowers a 9 × 17 vocabulary projection with 16 active
lanes. It uses distinct signed weights in each output row and verifies
all nine INT32 values. The 1-, 2-, 4- and 8-column GEMV commands take
60, 36, 24 and 18 cycles, respectively. AXI copies and command driver
overhead outside the GEMV command are excluded from that comparison.

The overlap fixture uses two 9 × 17 GEMVs at one active column and
16 lanes. The first activation and weight load precede the timed window.
The second weight transfer is 45 words. The serial and prefetch windows
cover that same transfer, both GEMVs, a nine-word output store and SYNC.
The seed is restored before each window. The stall sequence depends on
simulation time, so later transactions can experience different individual
stall lengths even with the same seed. Coincident read and compute
handshakes establish actual overlap independently of wall-cycle comparisons.

| Stall seed | Blocking cycles | Prefetch cycles | Coincident handshakes | Blocked dependent cycles |
| --- | ---: | ---: | ---: | ---: |
| `2847be65` | 269 | 205 | 9 | 43 |
| `01234567` | 225 | 167 | 14 | 6 |
| `44445555` | 243 | 176 | 11 | 19 |
| `91901933` | 245 | 181 | 10 | 20 |

Use `vvp build/v2_axi_top_tb.out +fixture=build/v2_axi_fixture.hex
+overlap_seed=HEX` after `make test-v2-axi` to replay one seed.

## Complete two-layer decoder

Reproduce with Icarus 12:

```sh
make test-v2-decoder
PYTHONPATH=. python3 sim/benchmark_v2_decoder.py --study memory
PYTHONPATH=. python3 sim/benchmark_v2_decoder.py --study scheduler --output build/v2_scheduler_study
PYTHONPATH=. python3 sim/study_v2_scheduler.py build/v2_scheduler_study/results.json
```

The full suite ran 36 decoder memory-schedule cases and 54 column-candidate
cases. The recorded decoder source was
`eb5631d3531561ac49c474ff8471795e09bc249b` with a clean working tree.
The reference used seeded packed INT8 weights, signed INT32 accumulators
and exact logits and greedy IDs. All cases passed. The memory sweep covers
8/16-wide layers, 2/4/12 prompt positions, and no, nominal, strong and
correlated AXI stalls. Each case appended four decode positions. TTFT
includes setup and all prompt positions through the first generated ID.
The timed runs skip the vocabulary head for earlier prompt positions.
Returned logits and IDs are included in the measured command and
AXI write cost.

| AXI stall regime, width 16 and four prompt positions | Streaming TTFT / decode cycles | Prefetch TTFT / decode cycles | Resident TTFT / decode cycles |
| --- | ---: | ---: | ---: |
| None | 8,329 / 9,100 | 8,057 / 8,828 | 4,663 / 3,680 |
| Nominal | 13,346 / 14,709 | 13,100 / 14,302 | 6,333 / 3,973 |
| Strong | 23,196 / 25,247 | 23,001 / 24,885 | 9,642 / 4,286 |
| Correlated bursts | 19,444 / 21,069 | 19,144 / 20,642 | 8,180 / 4,097 |

All schedules use the same elaborated 8 × 16 target and 2,048-word
scratch capacity. Streaming uses 429 words, prefetch 557 and resident
1,581. Under nominal stalls, resident weights reduce steady-state reads
from 5,288 to 168 bytes per step. Timed prefetch produced 57 coincident
AXI read and compute-tile handshakes in that workload. This task measures
simulation cycles. Frequency, physical throughput and pretrained quality
remain unevaluated. Historical V1 rows retain their own workload,
measurement source and numeric qualification. There is no matched V1
result for this command image.

## Pinned checkpoint RTL smoke result

`make test-v2-checkpoint CHECKPOINT=/path/stories260K.bin` passed under Icarus 12: three prompt positions plus one autoregressive position, 1,026 reference words checked (two vocabulary-logit vectors and selected IDs). Uses 32,768 scratch words, 131,072 mock AXI words and HEAD_DIM=8. Per-position simulated cycles: 75,000; 66,850; 76,998; 77,115. This is a limited integer-contract smoke test, not a full layer-by-layer checkpoint differential or quality acceptance. No pretrained randomized-backpressure campaign is claimed. See [RTL log](evidence/checkpoint-20261129/checkpoint-rtl.log).

## Scale-preserving decoder study

The corrected five-layer checkpoint RTL schedule was measured with the frozen prompt IDs [1, 7, 11], four greedy decode positions, 16 lanes, and 1, 2, 4, or 8 columns. Nominal and deterministic congested/backpressured AXI conditions were measured in Verilator simulation. Streaming weights yielded zero overlap. With no injected stalls, end-to-end cycles across prefill and four decode positions were 942,823 / 804,223 / 734,923 / 700,623 for 1 / 2 / 4 / 8 columns. Under stall mode 3 the corresponding totals were 2,114,677 / 1,978,682 / 1,906,553 / 1,873,242. AXI reads totaled 2,116,884 bytes and writes totaled 23,324 bytes per workload in both conditions. Exact per-position data, commands, scratch, hashes and tool versions are archived in `evidence/scaled-performance/results.json`. These are simulator cycles without an assumed clock rate. They do not establish board tok/s or F2 feasibility.

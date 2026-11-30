# V2 Phase 0 — Reproducible baselines

Provenance is simulation unless a row says otherwise. Simulated tokens/s and
cycles are not physical FPGA performance.

V1 source identity: tag `v1-four-personality-baseline`, commit
`d5069b35ba9790c08e7fdf776336c1de4fa9ec76`.

## Quality (standalone schema-v3, 2026-09-30)

From `docs/standalone-acceptance-20260930.md`. Context 128, balanced, INT8
matrices and INT8 head. Gates: next-token agreement ≥90%, NLL degradation ≤5%.

| Model | Validation | Held-out | Held-out NLL | Full-RTL output tokens |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B (calibrated INT8 candidate) | 94.04% | 94.14% | −0.207% | 8 |
| Qwen3.5-0.8B (raw INT8, repaired RoPE ref) | 96.78% | 95.51% | +0.068% | 8 |
| LFM2.5-230M (raw INT8) | 93.75% | 95.41% | +0.338% | 8 |

These held-out splits are consumed. Do not rerun them for curiosity. Historical
Qwen3.5 78.125% figures used a defective reference and are not a V2 baseline.

## Fixed-tape RTL performance (published 2026-10-03)

Source: `docs/evidence/benchmarks-20261003-complete/`. Sum of per-step `cycles`
from each run’s counters. Simulator AXI scenarios, not physical DRAM.

### Qwen3-0.6B

| Index | Personality | Workload | Steps | Cycle sum |
| ---: | --- | --- | ---: | ---: |
| 0 | compact | short-a | 5 | 30,934,852 |
| 1 | balanced | short-a | 5 | 30,714,282 |
| 2 | compute | short-a | 5 | 30,621,539 |
| 3 | buffered | short-a | 5 | 30,697,735 |
| 4 | compact | short-b | 8 | 49,497,099 |
| 5 | balanced | short-b | 8 | 49,146,604 |
| 6 | compute | short-b | 8 | 48,995,472 |
| 7 | buffered | short-b | 8 | 49,117,208 |
| 8 | balanced | axi-stress | 5 | 57,013,790 |
| 9 | compute | axi-stress | 5 | 57,006,425 |

Compact→compute short-a: −1.01%. Balanced→stress: +85.6%. Compute vs balanced
under stress: −0.013%.

### Qwen3.5-0.8B

| Index | Personality | Workload | Steps | Cycle sum |
| ---: | --- | --- | ---: | ---: |
| 0 | compact | short-a | 5 | 41,397,271 |
| 1 | balanced | short-a | 5 | 41,239,961 |
| 2 | compute | short-a | 5 | 40,009,856 |
| 3 | buffered | short-a | 5 | 41,164,749 |
| 4 | compact | short-b | 8 | 66,052,812 |
| 5 | balanced | short-b | 8 | 65,794,321 |
| 6 | compute | short-b | 8 | 64,122,837 |
| 7 | buffered | short-b | 8 | 65,672,779 |
| 8 | balanced | axi-stress | 5 | 74,453,879 |
| 9 | compute | axi-stress | 5 | 74,379,508 |

Compact→compute short-a: −3.35%. Balanced→stress: +80.5%. Compute vs balanced
under stress: −0.10%.

LFM’s ten runs are preserved in `docs/evidence/benchmarks-20261003-14of20/`
and must not be repeated. Cycle tables for LFM were not re-aggregated in this
audit; use the preserved report files rather than inventing totals.

## Dense RTL (this change)

`make test-rtl` on the V2 branch (Icarus 12.0): MAC 10000 cases, 4-lane dot
product, 1000 tiled reductions, postprocess, 1000+100 autonomous networks, and
the new runtime-fabric bench all PASS. This is correctness, not a latency
baseline for transformers.

Host `tests.test_system.SystemTests` lane/personality/dispatch cases PASS
(112.3 s wall on this cloud VM). Cycle counts still match the dense analytical
predictor for idle-programmed `active_lanes`.

## Physical FPGA

No new Quartus/Vivado numbers. OpenTPU board figures in
`third_party/opentpu/docs/board.md` are upstream documentation, not a
Malleable dense-top measurement.

## Highest-impact bottleneck (from existing evidence)

For the published LLM tapes, widening the MXU (compact→compute) is a
low-single-digit cycle win. Combined AXI latency/stall/bandwidth stress is an
~80% cycle regression. **External-memory delivery and overlap, not extra
matrix columns, is the first-order LLM performance problem.** Phase 1 still
starts with a legal unified-fabric control path because personality rebuilds
cannot be the adaptation mechanism. Phase 2 should be the first performance
attack once that control path exists.

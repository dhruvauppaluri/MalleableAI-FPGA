# V2 performance scoreboard

Only measured numbers. Empty cells are unknown, not zero.

| Artifact | Metric | Value | Provenance |
| --- | --- | --- | --- |
| Qwen3 short-a compact | RTL cycle sum | 30,934,852 | evidence 2026-10-03 |
| Qwen3 short-a compute | RTL cycle sum | 30,621,539 | evidence 2026-10-03 |
| Qwen3 short-a compact→compute | Cycle delta | −1.01% | derived |
| Qwen3 short-a balanced stress | RTL cycle sum | 57,013,790 | evidence 2026-10-03 |
| Qwen3.5 short-a compact→compute | Cycle delta | −3.35% | derived |
| Qwen3.5 short-a balanced stress | vs balanced | +80.5% | derived |
| Dense runtime fabric | Numeric mismatch vs fixed lanes | 0 (PASS) | Icarus 2026-11-28 |
| Ping-pong scratchpad | Bank aliasing | 0 (PASS) | Icarus 2026-11-28 |
| Scheduler LUT | Illegal configs | 0 (PASS) | Icarus 2026-11-28 |
| Analytical prefetch | Overlap cycles vs no-prefetch | >0 analytical | host 2026-11-28 |
| DMA overlap 4 tiles 8/8 | serial vs ping-pong cycles | 73 vs 46 | Icarus 2026-11-28 |
| Streaming attention | vs integer golden | PASS | Icarus 2026-11-28 |
| Qwen3 compact short-a residual ping-pong | Model save vs serial | 38.0% | frozen-tape closed form, not new RTL |
| Qwen3 balanced AXI-stress residual ping-pong | Model save vs serial | 10.3% | frozen-tape closed form, not new RTL |
| LUT vs float softmax dim64 seq256 scaled | max abs i8 | 9 | host 2026-11-28, seed 20261128 |
| OpenTPU in tree | present | false | ADR-0011 deleted `third_party/opentpu` |
| KV cache cfg strobe | tokens cleared | 0 (PASS) | Icarus 2026-11-28 |
| Host fusion (tiny llama spec) | exposed cycle delta | −24 | analytical, not Fmax |
| Linear tape fit vs mean | MAE | 7.39e6 vs 1.01e7 | frozen Qwen3 cycles |
| Speculative decode | enabled | false | memory-bound tapes |
| Physical FPGA tok/s | — | unavailable | no Quartus |

## Verified integration branch

The Icarus AXI/GEMV fixture completed in 85 cycles with three active lanes.
Its GEMV command took 30 cycles at one lane and 18 at three. See the
[measured experiments](PERFORMANCE_EXPERIMENTS.md) for scope and commands.

The 9 × 17 case took 60/36/24/18 GEMV cycles at 1/2/4/8 columns. The matched
blocking-load and prefetch windows took 269 and 205 cycles at the default
seed. These are Icarus projection measurements.

## Full decoder, width 16 and nominal AXI stalls

| Schedule | TTFT cycles | Four decode steps | Numerical check |
| --- | ---: | ---: | --- |
| Streaming | 13,346 | 14,709 | Bit-exact |
| Prefetch | 13,100 | 14,302 | Bit-exact |
| Resident | 6,333 | 3,973 | Bit-exact |

These are measured Icarus cycles with the same 8 × 16 elaboration.
See [performance experiments](PERFORMANCE_EXPERIMENTS.md).

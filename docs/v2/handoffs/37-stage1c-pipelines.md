# 37 · Stage 1c: accumulator, divider and legality pipelines

Timing numbers are **post-synthesis estimates** (Vivado 2025.2, VU47P, out-of-context,
4 ns target, Qwen3 size with UltraRAM scratch). None is post-route or a board result.
Reports: [evidence](../evidence/f2-stage1bc-20261222/README.md).

## What Stage 1b measured

The cuts of [34](34-registered-decode.md), [35](35-append-beats.md) and
[36](36-qwen-memories.md) moved the Qwen3-size WNS from -6.856 ns to -3.448 ns
(block RAM scratch) and -3.612 ns (UltraRAM), LUTs from 41% to 17%, and block RAM with
UltraRAM scratch from 67% to 29%. The attention sums map to LUTRAM. UltraRAM costs
0.16 ns, within run-to-run variation, so this round uses it.

## Paths and changes

| Path (1b slack) | Change |
|---|---|
| Scratch read → RMS sum, attention dot sums, QMAX (-3.6, -3.3, -3.2) | One shared pipeline: operands and magnitudes, products, accumulators. Score events travel through it too, so a key costs no extra cycle |
| Scratch read → RMS divider input (-2.8) | Uses the shared product register |
| Query → block table → prefetch hint address (-3.4), which also fed every engine address (-2.9 to -1.5) | The hint has its own table read port and three registered stages. A `SEQ_PREFETCH` waits three more cycles for legality |
| Reservation and hint span products → legality (-2.0 after the first pass) | Registered. A paged sequence command waits one more cycle |
| Layer → segment counts → `seg_words` (-2.2) | The segment table fills in two cycles |
| Reciprocal refinement (-2.0) | The factor `2 - D*x` has its own stage: three per iteration instead of two |
| SwiGLU result → fault check → all state (-2.0) | Rounded value, fault flag and the divisor are registered |
| Dispatch → scratch address (-1.8) | In IDLE the first read address no longer depends on `start` |
| Gearbox shift count (-1.7) | `beat_kept` is registered with `gear_skip` and `gear_take` |

## Result

| | 1b, UltraRAM | 1c |
|---|---:|---:|
| WNS at 4 ns | -3.612 ns | **-1.466 ns** |
| Total violation | -20,624 ns | -9,678 ns |
| Estimated clock | 131 MHz | 183 MHz |
| LUTs | 221,384 | 220,231 |

At the baseline size (block RAM scratch) the WNS went from -3.057 ns to -1.676 ns; the
worst path is `out_index` → scratch read address.

Worst remaining groups at Qwen3 size: `index` → scratch read address (-1.47, 1,144 endpoints), hint
spans and attend legality (-1.33, -1.19, one endpoint each), layer → segment, copy and
beat addresses (about -1.07), `weight_stream` group sums (about -0.98, most endpoints).

## Checks

Run on the F2 instance on the sources of 9e1fbc0.

| Check | Result |
|---|---|
| `make test-rtl` | 222 checks pass (the 214 of 902008e and 8 for the configurations added there) |
| `test-v2-qwen-shapes test-v2-consumers test-v2-tied test-v2-ring test-v2-ring-faults test-v2-transport test-v2-context test-v2-vector-outputs` | pass |
| `test-v2-reciprocal-pipe` | pass, with the testbench latency updated |
| `make test-host` | 149 OK |
| `make synth-v2-axi`, Verilator lint at 8 and 128 components, 1 and 4 lanes | pass |
| `make test-f2-tools` | pass (Linux) |

The 28-layer Qwen3 checkpoint run was not repeated.

## Simulated cycle cost

| Workload | Stage 1 | 1b | 1c | Total change |
|---|---:|---:|---:|---:|
| Stories260K shape, decode per token | 23,618.5 | 23,963.5 | 24,302.5 | +2.90% |
| Same, congested memory | 36,516.3 | 36,768.8 | 36,947.8 | +1.18% |
| Same, time to first token (8-token prompt) | 105,498 | 107,723 | 110,435 | +4.68% |
| Qwen3 shape (128-byte streams), decode step | 608,487 | 608,677 | 608,908 | +0.07% |

Both workloads use synthetic weights. These are simulation cycles, not board throughput.

## Place and route

`tools/f2/pnr_ooc.tcl` places and routes a synthesis checkpoint out of context with IO
delays and a clock source, and reports timing after each step.

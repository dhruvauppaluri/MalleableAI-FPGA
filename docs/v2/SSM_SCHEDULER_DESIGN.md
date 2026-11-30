# Temporal scheduler design and measurements

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Checkpoint acceptance update — 2026-11-29

The fractional-weight packing fix is committed and nonzero RTL tests pass. Current pretrained integer quality fails; see NUMERICAL_VALIDATION.md. The 36-case corrected synthetic memory study is recorded in PERFORMANCE_EXPERIMENTS.md. No AWS F2 timing, board throughput or checkpoint deployment acceptance is claimed. Learned scheduling remains deferred until numerical correctness and representative execution are established.


The host experiment uses real Icarus completions from the full INT8
decoder. Inputs are static shape, position, phase and candidate columns,
plus counters from the last retired position (AXI stalls, read beats,
overlapping reads and compute, and cycles). The four-state model consumes
only observations available before the next decision. Per-token AXI
epochs replay the same seed and correlated pressure for each candidate
from a drained command boundary and the same logical KV state. The
evaluation excludes future telemetry, model IDs, and memory seed IDs
from predictor inputs.

Fit on eight complete 8/12-wide MQA traces under nominal or strong stalls.
Hold out two 16-wide GQA runs with correlated congestion. Compare 2, 4
and 8 active matrix columns with 16 lanes and a common prefetch schedule.
The diagonal SSM uses a bounded stable-pole search and a fitted linear
readout. The four-state GRU jointly trains gates and readout. The MLPs
use eight hidden units, with and without the previous observation.
The Q10 model quantizes recurrence state and pole while retaining the
same host readout.

| Predictor | Evaluation MAE (cycles) | P95 abs. error (cycles) | Best-column agreement |
| --- | ---: | ---: | ---: |
| Analytical | 267 | 569 | 100% |
| Linear | 723 | 1,036 | 100% |
| Stateless MLP | 2,450 | 2,861 | 100% |
| History MLP | 1,271 | 3,056 | 100% |
| GRU | 370 | 1,573 | 100% |
| Diagonal SSM | 287 | 1,341 | 100% |
| Q10 SSM | 287 | 1,341 | 100% |

Across 20 held-out decisions, the per-token oracle, exhaustive offline
choice, fixed eight columns and the actual Q10 SSM RTL replay each took
97,801 cycles. Fixed two/four columns took 103,491/99,541 cycles.
The feedback rule that switches to four columns after a position with
over 50% AXI stall cycles took 99,444 cycles on actual RTL replay.
All learned policies had zero measured candidate regret on this split.
The Q10 recurrence deviated from floating state by at most 0.00119.
Host predictor selection and recurrence added approximately 39 μs median
for Q10 on this runner. FPGA clock frequency was unavailable, so host
time stays in measured time units. Eight columns already won throughout
this action space. The measured result gives no reason to deploy the SSM
or build an on-chip recurrence for this target.

The current observation is token-granularity measured telemetry. Future
tile-level experiments need hardware-visible queue depths, per-bank
ownership, outstanding requests, separate transaction latency and useful
MAC utilization. On-chip work would require fixed-point readout, DSP and
BRAM cost, timing, and a measured comparison with a table or decision tree.

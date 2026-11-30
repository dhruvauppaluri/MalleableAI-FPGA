# Memory bottlenecks

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Checkpoint acceptance update — 2026-11-29

The fractional-weight packing fix is committed and nonzero RTL tests pass. Current pretrained integer quality fails; see NUMERICAL_VALIDATION.md. The 36-case corrected synthetic memory study is recorded in PERFORMANCE_EXPERIMENTS.md. No AWS F2 timing, board throughput or checkpoint deployment acceptance is claimed. Learned scheduling remains deferred until numerical correctness and representative execution are established.


The PR head has no external AXI in its dense top. The standalone
`dma_overlap_tb` measures two timing engines configured with per-tile
latencies. Its 73 serial, 46 buffered, and 27 overlapping cycles describe
that test model. The frozen tape projection estimates buffering from
historical counters.

The integrated v1 slice uses aligned 32-bit AXI4 incrementing bursts, splits
at 4 KiB and 256 beats, and allows one outstanding read or write burst. The test transfers six read
beats (24 bytes, three bursts) and two write beats (8 bytes, two bursts).
Separate AXI address/data handshakes and delayed responses are exercised.
Read and write error injection stops subsequent bursts and produces a failed
tagged completion. External writes that completed before a write error cannot
be rolled back. A read error likewise may leave partial local data, which
cannot be consumed because dispatch halts.

Each GEMV consumes one packed activation vector and row-padded packed weight
words. The scratchpad range of a pending prefetch is owned by DMA until
completion. An independent GEMV can read and write different ranges while
DMA fills the next weight region. The controller backpressures overlapping
input and output ranges and drains prior command completions before SYNC.
A failed prefetch produces an error completion and halts later dispatch.

The matched two-GEMV fixture replaced the serial next-weight load with a
prefetch. At the default stall seed it decreased the measured window from
269 to 205 cycles. Nine cycles had both a read beat and a compute tile
handshake. The dependent GEMV waited 43 cycles while the next-weight
region was still filling. Both modes transferred the same data and
produced matching AXI output. Three other seeds gave the same direction
of effect. See [measured experiments](PERFORMANCE_EXPERIMENTS.md).

The scratch storage is a multiported behavioral memory with range
ownership. Its physical mapping and sustained traffic rates are open.
No KV or per-token bandwidth is measured in this fixture. Add a mapped,
banked scratch implementation and workload telemetry before assigning
the end-to-end bottleneck. Track traffic by tensor class, response
latency, queue and outstanding occupancy, bandwidth and compute starvation.

The integrated two-layer decoder stores causal KV in scratch. Its
benchmarks count external transfer by AXI handshake. At width 16, a
steady-state streaming decode position reads 5,288 bytes of parameters,
including 5,120 matrix bytes, and writes 132 bytes of checked logits and
token ID. The same position with resident weights reads 168 bytes.
KV has no external traffic in this small fixture. Measured residency
therefore attacks a larger bottleneck than overlapping the unchanged
streaming transfer. The tested scratch allocations are 429, 557 and
1,581 words for stream, prefetch and resident schedules respectively.

`make formal-v2-dma` checks 16-cycle DMA safety from reset. It asserts
address and burst stability while stalled, 4 KiB limits, outstanding
address conservation, successful-descriptor word conservation, and write
data stability with the assumption that scratch data stays stable while
a local write-stream address is stalled. No fairness assumption is
needed for these safety assertions. There is no unbounded progress proof.

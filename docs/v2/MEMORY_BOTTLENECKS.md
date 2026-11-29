# Memory bottlenecks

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

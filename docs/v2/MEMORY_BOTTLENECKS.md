# Memory bottlenecks

The PR head has no external AXI in its dense top. The standalone
`dma_overlap_tb` measures two timing engines configured with per-tile
latencies. Its 73 serial, 46 buffered, and 27 overlapping cycles describe
that test model. The frozen tape projection estimates buffering from
historical counters.

The integrated v1 slice uses aligned 32-bit AXI4 incrementing bursts, splits
at 4 KiB and 256 beats, and serializes descriptors. The test transfers six read
beats (24 bytes, three bursts) and two write beats (8 bytes, two bursts).
Separate AXI address/data handshakes and delayed responses are exercised.
Read and write error injection stops subsequent bursts and produces a failed
tagged completion. External writes that completed before a write error cannot
be rolled back. A read error likewise may leave partial local data, which
cannot be consumed because dispatch halts.

Each GEMV consumes one packed activation vector and row-padded packed weight
words. Results use one word per output element. The default scratchpad
serves compute and DMA serially, with no demonstrated overlap. There is no
KV traffic or per-token bandwidth in this fixture. Add explicit bank
ownership and read-completion visibility, then measure overlapping AXI
transfer and MAC issue over the same tiles in serial and buffered runs.
Collect traffic by tensor class, response latency, queue and outstanding
occupancy, bandwidth, stalls, and compute starvation. Keep historical
latency and bandwidth hypotheses separate from integrated V2 results.

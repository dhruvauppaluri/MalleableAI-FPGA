# Performance experiments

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

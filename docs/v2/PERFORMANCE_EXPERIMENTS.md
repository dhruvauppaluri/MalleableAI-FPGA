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

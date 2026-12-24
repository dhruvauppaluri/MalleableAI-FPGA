# F2 shell routing evidence, 2026-12-23

`cl_malleable` placed and routed in AWS's small shell (0x10212415, HDK 2.4.1, Vivado
2025.2) with AWS's own build scripts and default directives. 250 MHz `clk_main_a0`.
Sources: commit b0dac81 (hashes in `rtl.sha256`).

| Check | Result |
|---|---|
| Setup | +0.001 ns, 0 of 540,001 endpoints fail |
| Hold | +0.010 ns, 0 fail |
| Pulse width | 0.000 ns, 0 fail |
| Routing errors | 0 of 292,371 nets |
| Pins without a clock | 35, all inside AWS's shell |
| Size | 114,747 LUTs in this design |

The margin is 1 ps, so this is one good placement, not a safe frequency. This page shows
that the design meets timing; it does not show that it works on a card.
`timing_summary.rpt` is the first part of Vivado's report. Host names are redacted.

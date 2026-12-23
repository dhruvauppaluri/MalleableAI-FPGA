# Wide engine in the F2 shell, 2026-12-23

The 32-port, 16-lane engine of ADR-0018, placed and routed in AWS's small shell (0x10212415,
HDK 2.4.1, Vivado 2025.2), 250 MHz `clk_main_a0`. Sources: commit 101975e (`rtl.sha256`).
AWS's build scripts, placement directive `ExtraNetDelay_high`; build c6b of
[handoff 40](../../handoffs/40-wide-engine-timing.md).

| Check | Result |
|---|---|
| Setup | +0.035 ns, 0 of 921,454 endpoints fail |
| Hold | +0.010 ns, 0 fail |
| Pulse width | 0.000 ns, 0 fail |
| Routing errors | 0 of 540,310 nets |
| Pins without a clock | 35, all inside AWS's shell, as in the first image |

| Used by this design | Count |
|---|---:|
| LUTs | 199,885 |
| Registers | 253,027 |
| DSPs | 2,180 |
| UltraRAM | 216 |
| Block RAM (36 kb + 18 kb) | 221 + 14 |

This image has the reset fault described in handoff 40. It matters only when a run is aborted
and another starts within microseconds. Host names and paths in the reports are shortened, and
`timing_summary.rpt` is the first part of Vivado's report.

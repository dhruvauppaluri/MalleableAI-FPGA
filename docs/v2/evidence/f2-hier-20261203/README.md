# F2 synthesis: hier (20261203)

Vivado out-of-context synthesis of `v2_axi_top` for the VU47P on an AWS F2 instance.
Synthesis only: no placement, routing or board run. Host, license server and IP details are redacted.

- Commit: `d052ebbf76ea78a8b51fb3f79bd63f1fec21213c`
- Command: `tools/f2/run_synth.sh hier -flatten none`
- Parameters, tool version and source list: `run.txt`
- Key numbers: `summary.txt`
- Full log: `synth.log`; reports: `utilization*.rpt`, `ram_utilization.rpt`, `timing_*.rpt`

Interpretation is left to the reviewer; compare against `../f2-ooc/` (the 2026-12-03 baseline).

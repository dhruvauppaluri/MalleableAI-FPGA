# F2 synthesis: hier (20261218)

Vivado out-of-context synthesis of `v2_axi_top` for the VU47P on an AWS F2 instance.
Synthesis only: no placement, routing or board run. Host, license server and IP details are redacted.

- Commit: `e5c863423358179f9f5427c65e9d17747445656b`
- Command: `tools/f2/run_synth.sh hier -flatten none`
- Parameters, tool version and source list: `run.txt`
- Key numbers: `summary.txt`
- Full log: `synth.log`; reports: `utilization*.rpt`, `ram_utilization.rpt`, `timing_*.rpt`

Interpretation is left to the reviewer; compare against `../f2-ooc/` (the 2026-12-03 baseline).

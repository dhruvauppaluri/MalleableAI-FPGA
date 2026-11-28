# V2 next steps

The 12-phase in-repo plan is executed. Remaining work is **not** another
compiler skeleton; it needs hardware or new authorized quality runs.

1. Keep this branch off `main`. Do not rerun held-out/LFM.
2. Do not fake OpenTPU masks (ADR-0010).
3. Physical FPGA when Quartus and a board exist (`docs/v2/physical_fpga.md`).
4. INT4/microscaling on Qwen only with a new validation, never consumed splits.

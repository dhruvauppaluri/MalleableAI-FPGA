# V2 next steps

1. Keep this branch off `main`. Do not rerun held-out/LFM. Do not restore OpenTPU.
2. Lower weights onto V2 GEMM/attention/KV for actual decode (compile-only today).
3. Physical FPGA when Quartus and a board exist.
4. INT4 on Qwen only with a new validation, never consumed splits.

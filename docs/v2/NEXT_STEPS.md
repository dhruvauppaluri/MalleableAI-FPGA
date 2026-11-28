# V2 next steps

1. Keep this branch off `main` until review. Do not rerun held-out/LFM benches.
2. Drive `dma_overlap` from real AXI beat counts on a frozen Qwen tape (not a
   synthetic 8/8 fill/compute).
3. Raise streaming attention to DIM=64 / longer context and compare logit error
   to a float softmax reference (report the LUT gap; do not hide it).
4. One OpenTPU compute-sized image with legal masks, or a written bit-exact fail.
5. No on-chip MLP/RL until 2–4 have numbers.

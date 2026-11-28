# V2 next steps

1. Keep this branch off `main` until review. Do not rerun held-out/LFM benches.
2. Phase 1 follow-on: one OpenTPU compute-sized image with documented legal
   column/lane masks, or a written finding that the pinned MXU cannot mask
   without a rebuild. Bit-exact DRAM/TMEM required.
3. Phase 2: pick one frozen short tape and add overlap/bytes-per-token
   counters; try the smallest double-buffer or DMA-outstanding change;
   compare to the Phase 0 cycle sums.
4. Do not start on-chip MLP, RL, or speculative decoding until 2–3 have
   numbers.
5. When adding kind-7 fields, write an ADR and extend
   `sim/malleable_runtime_config_tb.sv`.

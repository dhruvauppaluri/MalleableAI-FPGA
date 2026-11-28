# V2 next steps

1. Keep this branch off `main` until review. Do not rerun held-out/LFM benches.
2. Wire ping-pong scratchpad into a DMA path and count overlap vs the 2026-10-03
   tapes (Phase 2).
3. One OpenTPU compute-sized image with legal masks, or a written bit-exact fail.
4. Train the linear cost model on Verilator counters; compare regret to LUT.
5. Do not start on-chip MLP, RL, or speculative decoding until 2–4 have numbers.

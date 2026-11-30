# V2 next steps (2026-11-30)

These steps are ordered by measured impact. Each lands with bit-exact RTL
tests and counter-based measurements.

1. **Vector lanes.** Element-serial vector and attention work is about
   53% of a streamed decode token.
   - Widen `v2_scaled_ops` to process several Q16 elements per cycle
     (RMS sum, residual, SwiGLU, RoPE, quantise).
   - Fuse the activation max into the producing operation.
   - Make attention single-pass over KV, processing all query heads of a
     GQA group together.
2. **KV and scale traffic on the wide port.** Narrow DMA is about 20% of
   a token. Move KV history and row scales to wide bursts, and keep KV in
   on-chip banks for short contexts.
3. **Bank the remaining scratch (P2b).** Split it into activation, KV,
   table (exp ROM, RoPE) and staging banks with at most 2 ports each.
   Retire the legacy column GEMV path from the product build.
4. **Compiler scale-up to Qwen3-0.6B.**
   - Support head_dim 64/128, q/k-norm, half-split RoPE (offline row
     permutation or a contract flag), vocabulary tiling and 32-bit
     descriptors.
   - Re-derive accumulator widths for 128-element heads.
   - Gate on a new, never-used validation split, then on reduced-layer
     RTL bit-exactness under Verilator.
5. **On-device command ring.** Fetch commands from HBM and interrupt per
   token. Measure `host_wait_cycles` on F2 first.
6. **F2 bring-up.** These steps need the owner's AWS account and approval
   for each paid action.
   - Vivado out-of-context synthesis of `v2_axi_top` for `xcvu47p`.
   - Then wire `w_axi`/`m_axi` to HBM pseudo-channels through the PR 5
     adapter, and use the PR 6 host transport.
7. **Prefill batching.** Lower prompt tokens layer-major so `STREAM_GEMV`
   uses `tokens > 1` (weight reuse already implemented and tested).
8. **INT4 weights** in `stream_gemv`, unpacked before the MACs, with a
   fresh-split quality gate.
9. **SSM / learned scheduling.** Only after steps 1–6 produce real
   trade-offs and counter traces (plan in `AUDIT_20261130.md` §5).

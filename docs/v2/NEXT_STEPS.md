# V2 next steps (updated 2026-11-30, second pass)

## Done since the audit

- Wide-port weight streaming, embedding gather and telemetry (P0–P3).
- Fused row-scale restoration: row scales travel in the weight stream
  (`STREAM_GEMV_Q16`). There is no scale DMA and no requantise pass.
- Vector lanes for the division-free vector and attention loops
  (`VECTOR_LANES`, identical results at 1/4/8).
- Layer-major prefill batching: up to 4 prompt tokens share each weight
  pass and one KV-history load.

## Remaining, ordered by measured impact

These are measured at the Stories260K shape and extrapolated to Qwen3-0.6B.

1. **Exact reciprocal division for the vector unit.** Packing (÷ step),
   RMS scaling (÷ root), SwiGLU (÷ 1+e) and attention output (÷ Σp) each
   divide per element by a per-vector value. That keeps them serial,
   because per-lane wide dividers are too large for an FPGA. Replace
   them with a multiply by a precomputed reciprocal plus a one-step
   remainder correction. That is exact, so the results stay bit-identical.
   Then widen these stages and RoPE to `VECTOR_LANES`.
2. **Attention at head_dim 128 and long context.** Each key costs about
   2·head_dim/lanes cycles per head per pass. Make attention single-pass
   (online max) and process all query heads of a GQA group per key read.
   Stream KV history over the wide port instead of the 32-bit DMA.
3. **Bank the remaining scratch (P2b).** Split activations, KV, tables
   (exp ROM, RoPE) and staging into separate banks, each with at most 2
   ports. Retire the legacy column-array GEMV from the product build.
4. **Compiler scale-up to Qwen3-0.6B.**
   - head_dim 64/128 and q/k-norm.
   - Half-split RoPE, via offline row permutation or a contract flag.
   - Vocabulary tiling and 32-bit descriptors.
   - Re-derive accumulator widths for 128-element heads.
   - Gate on a new, never-used validation split, then on reduced-layer RTL
     bit-exactness under Verilator.
5. **On-device command ring.** Fetch commands from HBM and signal the
   host once per token. Measure `host_wait_cycles` on F2 first.
6. **F2 bring-up (needs the owner's AWS account and approval per paid
   action).**
   - Vivado out-of-context synthesis of `v2_axi_top` for `xcvu47p`.
   - Then `w_axi`/`m_axi` to HBM pseudo-channels through the PR 5 adapter,
     with the PR 6 host transport.
7. **INT4 weights** in `stream_gemv`, unpacked before the MACs, with a
   fresh-split quality gate.
8. **SSM / learned scheduling.** Only after real trade-offs and counter
   traces exist (plan in `AUDIT_20261130.md` §5). Candidate decisions now
   available:
   - prefill batch size against scratch
   - vector lane count against area
   - prefetch depth

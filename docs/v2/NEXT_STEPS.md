# V2 next steps (updated 2026-11-30, second pass)

## Done since the audit

- Wide-port weight streaming, embedding gather and telemetry (P0–P3).
- Fused row-scale restoration: row scales travel in the weight stream
  (`STREAM_GEMV_Q16`). There is no scale DMA and no requantise pass.
- Vector lanes for the division-free vector and attention loops
  (`VECTOR_LANES`, identical results at 1/4/8).
- Layer-major prefill batching: up to 4 prompt tokens share each weight
  pass and one KV-history load.

## F2 synthesis findings (2026-12-03) — these reorder the list below

Vivado 2025.2 out-of-context synthesis for the VU47P (default parameters,
`docs/v2/evidence/f2-ooc/`) found:

- **Timing fails by 70.9 ns at 250 MHz.** The estimated critical path is
  about 75 ns, so roughly 13 MHz as written. It runs from `v2_scaled_ops`
  to a scratch write through 717 logic levels, 601 of them carry chains:
  the per-element 96-bit divisions (`rounded()`, `/ length`) in one clock
  cycle. This is the same division problem as item 1 below, now measured,
  and it caps every cycle-count gain until it is fixed.
- **`v2_scaled_ops` uses 101k LUTs (42% of the design).** Those dividers
  are the cause.
- **`scratch` mapped to registers**, as the critique predicted. The run
  used the default `LOCAL_WORDS=256`, but the decoder needs 6,000–11,000
  words, so register mapping would be far worse at the real size.
- **`stream_gemv` reported 1,024 RAMB18s (512 tiles)**, where the four
  activation banks should need about 32. This is unexplained. Check the
  Vivado synthesis log for RAM-mapping messages before assuming a cause.
- **`stream_gemv` also uses 67k LUTs and only 16 DSPs**; the 8x8 products
  mostly land in LUTs.
- Resource use is otherwise modest: 18% of LUTs, 0.5% of registers, 1.9%
  of DSPs.

Caveats: the run was `-no_timing_driven`, synthesis only (no place and
route, no clock source location), and the default parameters are not the
parameters the decoder fixtures run with. Treat the numbers as an upper
bound on delay and a starting point, not a final result.

**Order of work from here** (item 1 is done, see the M1 note in
`PROJECT_STATE.md`; the cycle cost of the exact dividers is about +10%
decode and +18% time to first token, and can be trimmed later by
overlapping divider fill with the next vector operation):
1. ~~Replace the per-element divisions.~~ Done in simulation; re-synthesise
   and re-check the critical path.
2. ~~Bank the scratch so it infers RAM.~~ Done as banked LUTRAM with one write
   port per bank (M3). Re-run Vivado at the decoder's real `LOCAL_WORDS`;
   consider block or UltraRAM for the exp table and KV history afterwards.
3. ~~Explain the 1,024 RAMB18s in `stream_gemv` and steer INT8 products
   onto DSPs.~~ Cause found (dynamic sub-word writes); restructured in
   simulation and under Yosys. Confirm in Vivado.
4. Pipeline whatever remains on the critical path, then iterate with
   `docs/v2/evidence/f2-ooc/synth.tcl`.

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

## Vivado re-run after M1-M3 (2026-12-03, commit d052ebb, xcvu47p, 4 ns, LOCAL_WORDS=12288)

Evidence: [f2-baseline-20261203](evidence/f2-baseline-20261203/), [f2-hier-20261203](evidence/f2-hier-20261203/).
Post-synthesis estimate, no placement.

| | Before (f2-ooc) | After |
| --- | ---: | ---: |
| Worst setup slack | -70.9 ns | -11.8 ns (hier run -12.6 ns) |
| Logic levels, worst path | 717 (601 carry) | 72 (22 carry) |
| Whole design LUTs | 239,636 | 104,003 (69,764 as LUTRAM) |
| `v2_scaled_ops` LUTs | 101,107 | 11,133 |
| `stream_gemv` RAMB18 / DSP | 1,024 / 16 | 32 / 142 |
| Scratch | registers (Synth 8-4767) | LUTRAM, 85,737 LUTs; 8-4767 count 0 |

The fixes worked. The design is still about 64 MHz, not 250: the worst path chains two
combinational scratch reads (exponential-table lookup, then a second read feeding a
`rope_product` DSP) into a scratch write enable. **M3b: register the scratch read data and
pipeline the consuming loops**, then re-run `docs/v2/F2_RUN_PROMPTS.md`.

**M3b done (2026-12-03):** product scratch is block RAM with registered reads and a
registered write port; every reader presents its address one cycle early. Bit-exact;
+1.5% decode cycles. Evidence: [sync-scratch-20261203](evidence/sync-scratch-20261203/).
Next: re-run `docs/v2/F2_RUN_PROMPTS.md` on F2. Expect the scratch LUTRAM (~70k LUTs) to
become about 72 block RAM pairs and the double-read path to disappear; the next limits
are likely the arithmetic after the read register (RoPE multiply/round, attention score
scaling, `invalid` fan-in to the write port).

# V2 next steps · 2026-12-16

Use [the remaining work plan](REMAINING_WORK_PLAN.md) for the milestone IDs
and [the Qwen3 evidence](evidence/local-expansion/README.md) for actual coverage.
The plan is a snapshot from before the Qwen3 compiler changes.

1. Run Vivado OOC on the current top at 65,536 scratch words, 128 components
   per head, 28 sequence descriptors and 4,096 scores. Save the hierarchical
   utilization, worst paths and setup slack before picking pipeline cuts.
   A paid host requires explicit approval.
2. Extend paired KV reuse to groups larger than two and measure on hardware.
3. Integrate the standalone page manager with sequence addressing and
   arbitration. The [page AXI tests](handoffs/04-page-axi.md) use dedicated
   ports. Test competing traffic with the [MLP hints](handoffs/03-prefetch.md). Wire the tested command ring into a shell wrapper.
4. Preserve the consumed Qwen3 splits. Measure the corrected path's extra
   projection traffic and qualify additional model families independently.
5. Extend the bounded lane checks to multiple outstanding bursts, local
   address mapping, error drain and write-side ordering. Continue the
   sequence lifecycle and counter work from ADR-0014.
6. Use the F2 shell and HBM benchmark only after approval for each paid action.
   Record measured results separately from simulation.

## Historical timing evidence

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

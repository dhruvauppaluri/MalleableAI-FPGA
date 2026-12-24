# F2 Stage 1: bottlenecks and open issues before place and route (2026-12-19)

> Historical. The core has since [met 4 ns after routing](handoffs/38-timing-250mhz.md).

Branch `claude/f2-stage1-timing`. Everything here comes from **Vivado 2025.2
out-of-context synthesis** of `v2_axi_top` for `xcvu47p-fsvh2892-2-e` at a 4 ns (250 MHz)
constraint. **No placement, routing, F2 shell or board run has been done.** Every slack
below is a post-synthesis estimate. Post-route slack will be worse (wire delay, SLR
crossings, clock skew that out-of-context synthesis does not model). No number here is
a tokens/s or board-throughput figure.

Data: [Qwen3-size evidence](evidence/f2-qwen-20261218/README.md) (reports per run,
`path_families.txt` per run, compressed 3,000- or 30,000-path dumps under `paths/`, and
the Vivado/Python scripts under `tools/`). Handoffs [30](handoffs/30-timing-rope.md),
[31](handoffs/31-timing-region.md), [32](handoffs/32-timing-score.md),
[33](handoffs/33-timing-borrowed.md).

> **Update 2026-12-22:** items 1 to 7 are done and measured
> ([34](handoffs/34-registered-decode.md), [35](handoffs/35-append-beats.md),
> [36](handoffs/36-qwen-memories.md)). [Handoff 37](handoffs/37-stage1c-pipelines.md) has the
> next round and the current ranking: Qwen3-size WNS is -1.466 ns. Everything below
> describes the older RTL.

## Where timing stands

Baseline config (`LOCAL_WORDS=12288`, `HEAD_DIM=8`, flattened):

| Step | WNS | Total violation | Failing endpoints |
|---|---:|---:|---:|
| e5c8634 (start of Stage 1) | -7.203 ns | -118,165 ns | 45,187 |
| 1: vector RoPE pipelined | -5.041 ns | -103,347 ns | 45,452 |
| 2: region bounds at config time | -4.846 ns | -85,031 ns | 45,848 |
| 3b: attention score pipelined | -4.277 ns | -71,378 ns | 43,746 |
| 3a + 3b: borrowed span registered (current) | -4.703 ns | -78,427 ns | 44,110 |

The current design closes at about **8.7 ns post-synthesis (about 115 MHz)**. The
-4.28 / -4.70 ns difference between the last two rows is run-to-run variation of the
legality cone, which neither change touched ([handoff 33](handoffs/33-timing-borrowed.md)).
Synthesis estimates move by about 0.5 ns between runs; compare path families, not
single WNS values. **250 MHz is not reachable with single-path trims.** More than
44,000 endpoints fail, and about 30 logic levels remain on many independent paths.
Every item in the next section needs a structural cut.

## Timing bottlenecks, in order (current RTL)

1. **Command legality in the dispatch cycle.** Per-layer descriptor LUTRAM (indexed by the
   incoming `command`), the `physical_bytes = extent * BLOCK_TOKENS * head_dim * 4` multiply,
   `attend_legal`/`append_legal`, `seq_attend_start`, the scaled unit's first read address
   (presented one cycle early), and the scratch BRAM address plus the read-select registers.
   -4.70 ns flattened, 2,112 endpoints. Fix: a registered decode stage in `v2_axi_top`.
   Capture `command`, evaluate legality from the registered copy, and dispatch the cycle
   after (one extra cycle per command). Iteration 2 already moved the region bounds out;
   the same per-layer precompute removes `physical_bytes` only partly, since `extent`
   changes at run time.
2. **Scaled write port into the DMA grant.** Scratch read data → product (UNPACK
   dequantise or vector product) → overflow check → `invalid` → `write_mask` →
   `cwe` → `dma_write_ok` → DMA state, address and count registers, and the scratch
   write stage. -4.65 ns hier, several hundred endpoints. Fix: register the scaled unit's
   write port (data, mask, address, enable) and take `invalid` from registered results;
   derive the DMA write grant from registered `cwe`. This adds one write latency. The
   scratch already forwards from its write stage (`registered_select.forward_q`), but that
   forwarding must cover the extra stage before any reader can rely on it.
3. **DMA gather address.** Scratch read → `gather_address` multiply → DMA state,
   `address` and `remaining`, and `foreground_valid`. -4.09 ns. Fix: register the gather
   index read and the product before the DMA request.
4. **QMAX maximum.** Scratch read → magnitude and compare → `maximum`. -3.82 ns,
   32 endpoints. Fix: one register stage on the lane magnitudes.
5. **Sequence engine write-data assembly (Qwen size only).** `entry_address` → the
   128-byte `beat_data`/`beat_strobe` loop over `MAX_HEAD_DIM` words → `m_axi_wdata`.
   -7.62 ns at lanes=8 with 128-byte streams, 1,024 endpoints, 52 levels; it does not
   appear at `HEAD_DIM=8`. Fix: register the beat offset and build each 32-bit lane with
   a mux on the registered word index instead of comparing every word's address.
6. **Weighted accumulator (Qwen size only).** `weighted` is 8 x `HEAD_DIM` x 75 bits
   (76,800 bits at `HEAD_DIM=128`) in flip-flops, with a 1,024-way read mux on the
   ATT_WRITE path and read-modify-write in ATT_ACCUM. Fix: one block-RAM bank per lane,
   read one cycle early, like the scratch.

Done in Stage 1: vector RoPE (1), region bounds (2), attention score scale and peak (3b),
borrowed span (3a). None of those families appears among the current worst paths.

## Fit issues (Qwen3 size, lanes=8, 128-byte streams)

| Resource | Used | Of VU47P | Note |
|---|---:|---:|---|
| LUTs | 523,058 | 40.1% | `sequence_state` alone is 278k (lanes=1: 66k) |
| Flip-flops | 113,783 | 4.4% | 76,800 are the `weighted` accumulator |
| Block RAM tiles | 1,352.5 | **67.1%** | scratch 768 RAMB36 (replicated read ports), sequence engine 448, score banks 68 |
| URAM | 0 | 0% | unused |
| DSP | 956 | 10.6% | |

(e5c8634 numbers; the current RTL is within 3% on every resource, see [the current Qwen3-size run](#current-qwen3-size-run).)

- **Block RAM is the binding resource.** 67% before the F2 shell, whose footprint has not
  been measured here. If the shell takes more than about a third of the remaining block
  RAM, the design will not fit. Moving the replicated scratch into URAM (960 blocks of
  288 Kb, unused) is the main relief.
- **Lanes scale the sequence engine badly.** Going from 1 to 8 HBM lanes adds 263k LUTs,
  almost all in `sequence_state` (write-data assembly and per-lane stream state).
- **Registers instead of RAM (Synth 8-4767):** `weighted`, the per-query `dot_sum`/`peak`
  arrays (small) and the sequence engine's `lengths` table. Only `weighted` matters at
  Qwen size.
- `weighted` needs `set_param synth.elaboration.rodinMoreOptions {rt::set_parameter
  dissolveMemorySizeLimit 200000}` to elaborate at all (Synth 8-3391 otherwise).
  `tools/f2/qwen_ooc.tcl` sets it. A full build flow must set it too until `weighted` is
  rewritten.

## Gaps before a meaningful place and route

1. **The command port is not timed.** Out-of-context runs set no input delays, so every
   path that starts at `command` (layer, head and sequence indices into the descriptor
   tables, opcode decode) is unconstrained. Bottleneck 1 is therefore worse than it looks.
   The registered decode stage fixes it; until then, add `set_input_delay` on `command`,
   `command_valid` and the AXI ports so these paths are timed.
2. **No clock tree estimate.** Vivado warns `Timing 38-242: HD.CLK_SRC of clock port clk
   is not set`, so out-of-context clock delay and skew are not estimated.
3. **No F2 shell.** The design is not yet wrapped in the AWS shell interface: no HBM
   controller or AXI SmartConnect, no DDR path for [migration](handoffs/15-migration.md),
   no command ring from the host (the ring needs a dedicated HBM port and host control
   wiring), and no host register map.
4. **Clock domains.** The HBM clock converter and the CDC report are still open
   ([KNOWN_ISSUES](KNOWN_ISSUES.md)). Only one clock (`clk`) exists in these runs.
5. **SLR placement.** The VU47P has several SLRs, with HBM attached at one edge. At 40% LUTs
   the design will spread across SLRs. No pblocks or SLR crossing registers exist yet,
   and an unpipelined SLR crossing costs on the order of a nanosecond.
6. **Physical response ordering** across HBM lanes is verified only in simulation
   ([reader safety](handoffs/27-reader-safety.md)).
7. **Flattened and hierarchical runs disagree on ranking.** The `borrowed` family was the
   worst flattened path and absent from the hierarchical top paths. Check both until
   placement settles it.

## Suggested order

1. Registered decode stage (bottleneck 1) and the registered scaled write port (2).
   These two remove most failing endpoints at both sizes.
2. Gather and QMAX register stages (3, 4).
3. Qwen-size items: write-data assembly (5) and the banked `weighted` (6), then re-run
   `tools/f2/qwen_ooc.tcl 8 128`.
4. Add input delays and `HD.CLK_SRC`, then a first out-of-context place and route at a
   relaxed clock (for example 5 ns) to measure wire delay and SLR effects before
   pushing for 4 ns.
5. Shell integration (needs the AWS shell sources; any paid AWS step needs the owner's
   approval).

## Current Qwen3-size run

`tools/f2/qwen_ooc.tcl 8 128 4096` on f5397c9 (all three iterations),
[l8-s128-iter3](evidence/f2-qwen-20261218/l8-s128-iter3/), flattened, post-synthesis:

| | e5c8634 | f5397c9 |
|---|---:|---:|
| WNS @ 4 ns | -7.862 ns | **-6.856 ns** |
| Total violation | -735,140 ns | -425,979 ns |
| Failing endpoints | 203,471 | 199,917 |
| LUTs | 523,058 (40.1%) | 538,642 (41.3%) |
| Flip-flops | 113,783 | 114,442 |
| Block RAM tiles | 1,352.5 (67.1%) | 1,354.5 (67.2%) |
| URAM | 0 | 0 |
| DSP | 956 | 964 |

Worst families from 30,000 paths ([path_families.txt](evidence/f2-qwen-20261218/l8-s128-iter3/path_families.txt)):

| WNS | Endpoints | Family | Bottleneck |
|---:|---:|---|---|
| -6.856 | 1,024 | `entry_address` → `m_axi_wdata` | 5 |
| -5.470 | ~10,400 | descriptor LUTRAM → `physical_bytes` → legality → scratch address | 1 |
| -4.401 | ~1,100 | `borrowed` → `state_strobe`/`state_beat` | 7 (below) |
| -4.108 | ~830 | scratch read → `invalid` → write stage and DMA | 2 |
| -3.836 | 62 | scratch read → `maximum` | 4 |

7. **A second `borrowed` path at Qwen size.** Iteration 3a registered the history-table
   read for commands in flight, but in IDLE `hint_owner` still reads `borrowed[src_row]`
   combinationally to pick the block-table owner for prefetch hints and dispatch-time
   addresses. That is the likely source of this family; it has not been traced yet. Fix:
   take it into the registered decode stage (1).

The Qwen-size worst path is set by bottleneck 5, which does not exist at the decoder
size. Fix it before judging the Qwen-size clock.

# F2 Stage 1: Qwen3-size fit and timing (2026-12-18/19)

Vivado 2025.2 out-of-context synthesis of `v2_axi_top` for `xcvu47p-fsvh2892-2-e` on the
F2 instance, 4 ns (250 MHz) clock constraint. **Every number here is a post-synthesis
estimate**: no placement, no routing, no F2 shell, no board run. Post-route results will
be worse. Nothing here is a tokens/s figure. Host details are redacted.

Qwen3 shape (`tools/f2/qwen_ooc.tcl`): `LOCAL_WORDS=65536 HEAD_DIM=128 SEQ_LAYERS=28
SCORE_WORDS=4096 VECTOR_LANES=4 LANES=16 MATRIX_COLUMNS=8 STREAM_TOKENS=4 LEGACY_OPS=0`,
with `HBM_LANES`/`STREAM_BYTES` as listed.

## Fit against VU47P capacity (synthesized, whole design, shell not included)

| Run | Source | LUTs (of 1,303,680) | FFs (of 2,607,360) | BRAM tiles (of 2,016) | URAM (of 960) | DSP (of 9,024) | WNS @ 4 ns |
|---|---|---:|---:|---:|---:|---:|---:|
| [l1-s32](l1-s32/): lanes=1, 32 B streams | e5c8634 | 260,358 (20.0%) | 104,045 (4.0%) | 1,304.5 (64.7%) | 0 | 572 (6.3%) | -8.232 ns |
| [l8-s128](l8-s128/): lanes=8, 128 B streams | e5c8634 | 523,058 (40.1%) | 113,783 (4.4%) | 1,352.5 (67.1%) | 0 | 956 (10.6%) | -7.862 ns |
| [l8-s128-hier](l8-s128-hier/), `-flatten none` | e5c8634 + iteration 1 | 522,739 (40.1%) | 114,657 (4.4%) | 1,352.5 (67.1%) | 0 | 964 (10.7%) | -7.623 ns |
| [l8-s128-iter3](l8-s128-iter3/): lanes=8, 128 B streams | f5397c9 (iterations 1-3) | 538,642 (41.3%) | 114,442 (4.4%) | 1,354.5 (67.2%) | 0 | 964 (10.7%) | **-6.856 ns** |

For scale, the decoder-sized baseline (`LOCAL_WORDS=12288`, `HEAD_DIM=8`) is 73,876 LUTs,
792.5 BRAM tiles and 572 DSP ([f2-baseline-20261218](../f2-baseline-20261218/)).

Reading the fit:

- Logic fits with room (40% LUTs at lanes=8). The F2 shell's own footprint is not
  included and has not been measured here.
- **Block RAM is the tight resource: 67%** before the shell. The scratch uses 768 RAMB36
  (65,536 words, replicated per read port), the sequence engine 448, the score banks 68.
  **URAM is unused**; moving the replicated scratch (or the sequence engine's buffers)
  into URAM is the obvious relief if the shell pushes BRAM over budget.
- Going from lanes=1 to lanes=8 doubles LUTs (+263k). Almost all of it is
  `sequence_state` (278k LUTs at lanes=8, 38.5k of them LUTRAM, against 66k at lanes=1):
  the 128-byte write-data and strobe assembly and the per-lane stream state.

## Eight-query score banks and weighted accumulators

- **Score banks: as intended.** `score_even`/`score_odd` (16,384 x 68 bits each) map to
  block RAM, 34 RAMB36 each (68 in total), as simple dual port (`ram_utilization.rpt`,
  Synth 8-5582 remaps them as deep block RAM for timing).
- **Weighted accumulators: not as intended.** `weighted` (8 queries x 128 components x
  75 bits = 76,800 bits) is not a RAM pattern: it has a 1,024-way read mux and per-lane
  read-modify-write. Vivado refuses to elaborate it by default (Synth 8-3391,
  [first-attempt-error.txt](l1-s32/first-attempt-error.txt)). `qwen_ooc.tcl` now sets
  `dissolveMemorySizeLimit 200000`, so it becomes 76,800 flip-flops (Synth 8-4767 and
  8-13159). That is most of `scaled_transform`'s 79k FFs, and its read mux accounts for
  most of the jump in `scaled_transform` (24k LUTs at `HEAD_DIM=8` to 88k) plus 87k LUTs
  absorbed into `attention_div`. Rewriting `weighted` as a banked block-RAM (one bank per
  lane, read one cycle early like the scratch) would remove both.

## The 10 worst path groups (l8-s128, `-flatten none`, iteration 1)

From the 30,000 worst unique-pin paths, grouped by start and end register
([tools/](tools/): `dump.tcl`, `families.py`). Path groups that share a cause are
listed once, with their combined endpoint count.

| # | WNS | Levels | Endpoints | Start → end (cause) | Proposed cut |
|---|---:|---:|---:|---|---|
| 1 | -7.623 | 52 | 1,024 | `sequence_state/entry_address` → `m_axi_wdata`: 128-byte write data and strobe assembled by a shift on the entry address | Register the beat offset and strobe one cycle before `m_axi_wdata`; assemble with a per-lane mux from the registered offset |
| 2 | -7.162 | 38 | ~10,400 | per-layer descriptor LUTRAM → `region_bytes` multiply → `attend_legal`/`append_legal` → `seq_attend_start` → scaled read address → scratch BRAM address (and `hit_q`/`forward_q`/`select_q`) | **Iteration 2 (done)**: region bounds per layer at config time. Next: `physical_bytes` multiply the same way, then a registered decode stage so legality is never in the same cycle as the scratch address |
| 3 | -5.310 | 37 | 2 | `sequence_state/owner` (block table) → `att_head_offset` DSP input | Register the block-table read (`physical`) before the address multiply |
| 4 | -5.282 | 37 | ~1,100 | `owner` → block-table LUTRAM → `hint_base2` multiply → `prefix_base` → `state_beat`/`state_strobe` | Same block-table read register; precompute `hint_base2` once per block instead of per beat |
| 5 | -5.217 | 35 | 1 | descriptor LUTRAM → legality → `scaled_transform/done` | Covered by the registered decode stage (2) |
| 6 | -5.179 | 37 | ~350 | `owner` → … → engine control (`head`, `position`, `state`, `tail_index`, `read_issue`, `read_capture`, `state_copy`) | Covered by (3)/(4): one registered block-table lookup feeds all of these |
| 7 | -4.905 | 51 | 768 | `scaled_transform/pair_index`/`dot_sum` → score-scale multiply chain (`numerator`) → score bank write and `peak` compare | Register the scaled score after the multiply; compare against `peak` one cycle later |
| 8 | -4.761 | 36 | ~100 | `owner` → … → `gear_take`/`gear_count`/`state_dirty` | Covered by (3)/(4) |
| 9 | -4.483 | 32 | 16 | descriptor LUTRAM → legality → `scaled_transform/state` | Covered by the registered decode stage (2) |
| 10 | -4.465 | 30 | 527 | scratch read → product/overflow check → `invalid` → write mask → `cwe` → DMA write grant and the scratch write stage | Register the scaled unit's write port (data, mask, address) and decide `invalid` from registered values; take the DMA write grant from registered `cwe` |

## Iterations on the baseline config (`LOCAL_WORDS=12288`, `HEAD_DIM=8`)

| Step | WNS | Total violation | LUTs | Evidence |
|---|---:|---:|---:|---|
| e5c8634 | -7.203 ns | -118,165 ns | 73,876 | [f2-baseline-20261218](../f2-baseline-20261218/) |
| Iteration 1: vector RoPE in three stages | -5.041 ns | -103,347 ns | 83,549 | [iter1-rope](iter1-rope/), [handoff 30](../../handoffs/30-timing-rope.md) |
| Iteration 1, `-flatten none` | -6.160 ns | -104,178 ns | | [iter1-hier](iter1-hier/) |
| Iteration 2: region bounds at config time | -4.846 ns | -85,031 ns | 73,885 | [iter2-region](iter2-region/), [handoff 31](../../handoffs/31-timing-region.md) |
| Iteration 2, `-flatten none` | -5.748 ns | -86,157 ns | | [iter2-hier](iter2-hier/) |
| Iteration 3b: attention score pipelined | -4.277 ns | -71,378 ns | | [iter3b-score](iter3b-score/), [handoff 32](../../handoffs/32-timing-score.md) |
| Iteration 3a alone (on iteration 2) | -4.769 ns | -78,388 ns | | [iter3a-borrowed](iter3a-borrowed/) |
| Iterations 3a + 3b (current) | -4.703 ns | -78,427 ns | 73,763 | [iter3-combined](iter3-combined/), [handoff 33](../../handoffs/33-timing-borrowed.md) |
| Iterations 3a + 3b, `-flatten none` | -4.761 ns | -78,486 ns | | [iter3-combined-hier](iter3-combined-hier/) |

The current RTL closes at about 8.7 ns post-synthesis (about 115 MHz). Routing will
lower that. Estimates of unchanged logic move by about 0.5 ns between runs
(see handoff 33). Reaching 250 MHz needs the structural cuts listed in
[the pre-place-and-route bottlenecks](../../F2_PRE_PNR_BOTTLENECKS.md).
Raw path dumps for every run are under [paths/](paths/).

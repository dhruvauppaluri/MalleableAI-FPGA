# 31 · Timing iteration 2: region bounds out of the dispatch cycle

All timing numbers are **post-synthesis estimates** (Vivado 2025.2, VU47P,
out-of-context, 4 ns target, no placement). None is post-route or a board result.

## Path

After [iteration 1](30-timing-rope.md) the worst family in the hierarchy-preserving
run (-6.16 ns, 2,112 endpoints) started at the sequence engine's per-layer
descriptor LUTRAM, went through the 64-bit `region_bytes = head_stride * kv_heads`
multiply into `append_legal`/`attend_legal`, then `seq_attend_start`, the scaled
unit's first read address and the scratch BRAM address.

## Change

`rtl/memory/seq_state_engine.sv`: the key and value region bounds of a layer
(end within the address space, no overlap, and the 16 GiB migration limit) depend
only on that layer's descriptors. They are now evaluated in the cycle after each
legal SEQ_CFG write and kept as one bit per layer (`region_fits`, `region_low`).
The engine raises `cfg_settling` for that cycle and `v2_axi_top` holds
`command_ready` low while it is set, so no command can be checked against a stale
bit. Descriptors are written nowhere else, and `have_*`/`configured` still gate
every use, so the legality results are unchanged. The engine unit testbench
follows the same rule as the top (waits while `cfg_settling`).

## Result

| Check | Result |
|---|---|
| `make test-seq-state` | 10 configurations PASS |
| `make -j3 test-rtl` | exit 0, 213 PASS, the same checks as before |
| `make test-host PYTHON=.venv/bin/python` | 149 OK |
| `make lint synth`, `make synth-v2-axi` | pass |
| Vivado baseline config ([iter2-region](../evidence/f2-qwen-20261218/iter2-region/)) | WNS -5.041 to **-4.846 ns**; total violation -103,347 to -85,031 ns; LUTs 83,549 to 73,885 |

The legality family moved from -5.04 to -4.59 ns; its next term is the
`physical_bytes = extent * BLOCK_TOKENS * head_dim * 4` multiply.

## What now limits the clock

1. Sequence engine internals (-4.85 ns): `borrowed` → block-table LUTRAM
   (`physical`) → `hint_base2` multiply → `prefix_base` → stream and state
   registers (`state_strobe`, `state_beat`, `gear_count`, `halted`).
2. Attention scores (-4.61 ns, 768 endpoints): `pair_index`/`dot_sum` →
   score-scale multiply chain → score bank write and the `peak` compare.
3. Legality cone (-4.59 ns): descriptor LUTRAM → `physical_bytes` multiply →
   legality → start → scaled read address → scratch BRAM.
4. Write port (-4.21 ns): scratch read → product and overflow check → `invalid`
   → write mask → DMA write grant and the scratch write stage.

Trimming one multiply at a time gains a few hundred picoseconds. Reaching 4 ns
needs the structural cuts listed in the
[Qwen3-size evidence](../evidence/f2-qwen-20261218/README.md). Iteration 3 takes
items 1 and 2.

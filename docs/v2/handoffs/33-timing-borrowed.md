# 33 · Timing iteration 3a: registered borrowed span for the block table

All timing numbers are **post-synthesis estimates** (Vivado 2025.2, VU47P,
out-of-context, 4 ns target, no placement). None is post-route or a board result.

## Path

After [iteration 3b](32-timing-score.md) the worst flattened family (-4.28 ns, about
300 endpoints) started at the sequence engine's history table: `owner`/`layer` selected
`borrowed[active_row]` and `parent_id[active_row]` out of 112 entries, compared the span
with `position`/`page_cursor` (`shared_run`), chose the block-table `lookup` owner,
read the `physical` LUTRAM, and fed slot and address arithmetic into `state_beat`,
`state_strobe`, `att_head_offset`, `position` and `head`.

## Change

`rtl/memory/seq_state_engine.sv`: `active_borrowed` and `active_parent` are captured from
`src_row` (the incoming command's sequence and layer) in every IDLE cycle. Every paged
command loads `owner <= query_id` and `layer <= ql` as it leaves IDLE, and `borrowed`
and `parent_id` are written only in IDLE, so the copies equal `borrowed[active_row]` and
`parent_id[active_row]` for the whole command. `shared_run`, `memory_end` and the
`lookup` mux use the copies. A simulation-only `$fatal` checks equality in every paged
`MOVE_ENTRY`, `S_ISSUE` and `S_RUN` cycle. `test-v2-paged-attention` (`paged_fork`)
exercises copied histories, so the check runs on non-zero spans.

## Result

| Check | Result |
|---|---|
| `make test-seq-state test-v2-seq` | 43 PASS, no assertion |
| `make -j3 test-rtl` (3a alone and 3a + 3b) | exit 0, 213 PASS each, the same checks as before; the assertion never fired |
| `make test-host PYTHON=.venv/bin/python`, `make lint synth`, `make synth-v2-axi` | pass |
| Vivado, 3a on iteration 2 ([iter3a-borrowed](../evidence/f2-qwen-20261218/iter3a-borrowed/)) | WNS -4.846 to -4.769 ns; total violation -85,031 to -78,388 ns |
| Vivado, 3a + 3b ([iter3-combined](../evidence/f2-qwen-20261218/iter3-combined/)) | WNS **-4.703 ns**, total violation -78,427 ns, 73,763 LUTs |
| Vivado, 3a + 3b, `-flatten none` ([iter3-combined-hier](../evidence/f2-qwen-20261218/iter3-combined-hier/)) | WNS **-4.761 ns** (iteration 2: -5.748 ns) |

The block-table family no longer appears among the worst paths in either flow.

## Run-to-run variation

3b alone reported -4.277 ns, and 3a + 3b reports -4.703 ns. The difference is the
legality cone (descriptor LUTRAM → `physical_bytes` multiply → `attend_legal` →
scaled read address → scratch BRAM). Neither 3a nor 3b changes that cone, but it was
better than -3.92 ns in the 3b run and is -4.70 ns here. Post-synthesis estimates of the
same logic therefore move by about half a nanosecond between runs. Compare families,
not single WNS values, and confirm with placement.

## What now limits the clock

See [the pre-place-and-route bottlenecks](../F2_PRE_PNR_BOTTLENECKS.md).

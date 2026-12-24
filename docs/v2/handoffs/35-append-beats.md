# 35 · Sequence append beats built from lines

Measured in Vivado on 2026-12-22 (post-synthesis): [handoff 37](37-stage1c-pipelines.md).
Item 5 of the
[pre-place-and-route bottlenecks](../F2_PRE_PNR_BOTTLENECKS.md): the worst path at
Qwen3 size (-6.86 ns, 1,024 endpoints, `entry_address` to `m_axi_wdata`).

`seq_state_engine` kept one head's words in index order. Each write beat compared
every word's address with the beat address and routed every word to every lane.

Words now go straight to their bus position as they are read from scratch: line
`r`, lane `j` holds the word for lane `j` of the entry's beat `r`. A beat selects
one line. At 128 components and 128-byte beats that is a 5-way select per lane
in place of a 128-way crossbar. Strobes come from one valid bit per position.

The entry's word offset is registered in the first `A_READ` cycle, which captures
no word. The append takes the same number of cycles.

# 36 · Attention sums in LUTRAM, optional UltraRAM scratch

Measured in Vivado on 2026-12-22 (post-synthesis): [handoff 37](37-stage1c-pipelines.md).
Both mappings are confirmed. Item 6 and the block RAM limit in the
[pre-place-and-route bottlenecks](../F2_PRE_PNR_BOTTLENECKS.md).

## Attention sums (`v2_scaled_ops`)

`weighted` held 8 x `HEAD_DIM` x 75 bits in flip-flops (76,800 at 128 components)
behind a 1,024-way read. It is now one bank per value lane and query parity with
one registered read and one write port. The bottleneck list suggested block RAM.
These banks are `distributed`, because block RAM is the resource that runs out and
each bank is only 128 rows deep.

`ATT_ACCUM` registers the products and reads the old sums, then writes the new
sums one cycle later. The same row returns only after the score lookup for the next
key, so no forwarding is needed. `ATT_WRITE` waits for the last write. An attention
command costs one more cycle, plus one per query.

## UltraRAM scratch (`scratch_mem`, off by default)

`SCRATCH_ULTRA=1` stores two words per 64-bit row, so one 4096 x 72 UltraRAM holds
8,192 words. At 65,536 words and 12 read ports that is 96 UltraRAMs (of 960) in
place of the 768 RAMB36 measured in Stage 1. If Vivado maps it this way, block RAM
at Qwen3 size falls from 67% to about 29%. The existing forwarding path supplies the
word when a read meets its own write, so the RAM's collision behaviour is unused.

UltraRAM has a slower read than block RAM, so compare both:

```sh
vivado -mode batch -source tools/f2/qwen_ooc.tcl -tclargs 8 128 4096 0 -out build/f2/qwen-bram
vivado -mode batch -source tools/f2/qwen_ooc.tcl -tclargs 8 128 4096 1 -out build/f2/qwen-uram
```

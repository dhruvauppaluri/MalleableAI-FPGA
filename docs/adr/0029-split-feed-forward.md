# ADR-0029: Wider feed-forward blocks in parts

Status: accepted, 2026-12-30.

## Why

A weight pass of the F2 image takes at most 4,096 input columns (`STREAM_MAX_COLUMNS`), and so does the command that makes the two input bytes.
Qwen3-1.7B has the attention of Qwen3-0.6B (16 query heads, 8 key/value heads of 128, 28 layers) and hidden width 2,048, all of which fit, but its
`down_proj` reads 6,144 columns. A larger limit would need a new chip image.

## Decision

`down(act(gate x) * up x)` is a sum over hidden columns. `split_feed_forward(spec, weights, parts)` cuts the block into `parts` narrower ones
(`mlp.`, `mlp.part1.`, ...) and sets `ff_parts`. Every part is an ordinary block of the scaled integer contract (ADR-0012, ADR-0020):

    h = h + down_0(act(gate_0 x) * up_0 x)
    h = h + down_1(act(gate_1 x) * up_1 x)

with the same `x`, the normalized state before the first part. Each part has its own two activation steps and its own scale for every row of its
matrices, and each `+` is the Q16 addition that exists. In real numbers this equals one block; the integers differ slightly from an uncut one,
and more scales can only be finer.

- `ff_parts` is part of a model's numeric contract. Without it nothing changes: programs of one part are identical, command by command and byte by byte.
- `compiler/scaled_integer.py` is the definition; `sim/batched_reference.py` and the compiler follow it. The sums alternate between two scratch
  regions that are free by then, so no more scratch is needed.
- `tools/f2/text_run.py` cuts a model on its own if its blocks are wider than 4,096.

No RTL changes.

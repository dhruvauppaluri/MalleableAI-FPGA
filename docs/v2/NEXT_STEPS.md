# V2 next steps

1. Add hardware tensor descriptors and graph lowering for the first complete
   two-layer GQA decoding fixture.
2. Extend measured AXI prefetch to mapped scratchpad banks and transformer tile schedules.
3. Map the verified column and lane datapaths to the target resource budget and qualify GEMM.
4. Establish measured deterministic baselines before training temporal models.

Keep protected and consumed validation data, historical V1 evidence, and
the dedicated Qwen accelerator separate from this work. See
[the prioritized fixes](PRIORITIZED_FIXES.md) for acceptance gates.

# V2 next steps

1. Add hardware tensor descriptors and graph lowering for the first complete
   two-layer GQA decoding fixture.
2. Add asynchronous DMA and bank ownership, then compare actual overlap.
3. Add verified independent matrix columns and vector lanes under target
   physical resource constraints.
4. Establish measured deterministic baselines before training temporal models.

Keep protected and consumed validation data, historical V1 evidence, and
the dedicated Qwen accelerator separate from this work. See
[the prioritized fixes](PRIORITIZED_FIXES.md) for acceptance gates.

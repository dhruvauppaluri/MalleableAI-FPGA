# ADR-0020: One weight image, and four input vectors a pass

Status: the single image is accepted as an option (`weight_correction=False`): it passed the
quality check (docs/v2/evidence/kv8-20261223); four inputs are part of the `KV8=1` F2 build,
which ran on the card on 2026-12-24. ADR-0012 and its residual
projection stay the default elsewhere.

## Why

The residual projection computes `(W0 X0 + W1 X0) + W0 X1`: X0 and X1 are the high and low bytes of
an input, W1 the error of the 8-bit weights W0. With the wide engine (ADR-0018) one pass over an
image serves both input parts, so X1 is free. W1 is not: it is a second image of every layer matrix,
42% of all weight bytes of Qwen3-0.6B, and weight bytes are what a decode step waits for.

Rounding the weights is not what the correction was needed for. In the floating-point model, with
only the weights rounded to 8 bits and one scale a row, 97.0% of next tokens stay the same and the
loss does not change (5,588 positions of development text). Seven bits give 93.6%, six 88.5%. The
error that matters comes from the activations, which have a few very large channels, and X1 removes it.

## Decision

1. `weight_correction=False` leaves W1 out: `y = W0 X0 + W0 X1`, both products restored to Q16 on
   their own, then added with the usual range check.
2. The engine takes four input vectors a pass (`INPUTS=4`): the high and low bytes of two positions.
   A second position then adds no weight traffic at all. Before, a pair of positions needed 1.5
   times the traffic of one with the correction, and would need twice without it.

## Consequences

- A step for two positions costs little more than a step for one, so guessing the next token pays
  off at a much lower hit rate.
- Four result words a cycle leave the engine when a matrix is at most 1,024 wide, so background loads
  (`PREFETCH`) then wait for the end of the pass.
- 1,024 more DSPs.

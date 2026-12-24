# ADR-0022: Commands that do the work of several

Status: accepted, `BATCHED=1`. [Measured on the card](../v2/evidence/two-lane-guesser-20261224/README.md), 24 December 2026: 1.13 times the speed.

## Why

With one weight image and byte caches, the work between the weight passes takes almost half of a step.
Most of it is not arithmetic. A vector command waits for its scan, its divider and its root before the
first result, and the next command starts after the last. A layer normalises 24 heads with 24
commands (3,171 cycles with the three layer norms) and quantises each input three times over (3,388).

## Decision

Three additions, all with the results of the commands they replace, word for word:

- `VECTOR_OP` 20, head RMS: `count / HEAD_DIM` vectors behind each other (at most 16), all with the
  `HEAD_DIM` gains at `auxiliary`. The sums of squares follow each other without a gap, each vector has
  a root unit of its own, and the scaled results follow without a gap.
- `VECTOR_OP` 21, high and low parts: `scaled_quantize` of the source to `destination` with its step
  at `auxiliary`, the remainder, and `scaled_quantize` of the remainder to `extra` with its step at
  bits 119:104. The remainder stays in a buffer in the unit. At most 4,096 words.
- `STREAM_GEMV_Q16` with address bit 3 set: the results of inputs 0 and 1 are added, and in twin mode
  (ADR-0021) those of 2 and 3, and each sum is written once. It replaces the `scaled_residual` after a
  single-image pass (ADR-0020). It takes two inputs on each side in use.

A sum outside signed INT32 fails the command, as it did in `scaled_residual`.

## Consequences

- Simulated: 16 heads of 128 words take 297 cycles in the unit, against 1,456; 1,024 words into high
  and low parts take 249, against 474 (`make test-batched-ops`). Command overhead comes on top.
- The remainder is no longer in scratch memory. Nothing else read it.
- 16 root units, a 256-row buffer and two adders an engine output, on each side.

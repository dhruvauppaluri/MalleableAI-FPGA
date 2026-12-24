# ADR-0021: A second position lane

Status: accepted, `SIDES=2`. [Measured on the card](../v2/evidence/two-lane-guesser-20261224/README.md), 24 December 2026: with the guesser 1.47 times the speed of one position a step.

## Why

With the byte cache (ADR-0019) and four inputs a pass (ADR-0020), a step for two positions reads the
same weights as a step for one. It still takes 1.44 times as long (43,188 against 30,022 cycles for
one layer of Qwen3-0.6B's shape in simulation), because the vector work and the attention run once for
each position. A guessed next token (docs/v2/evidence/f2-wide-20261223) then costs 44% of a step.

Both positions do exactly the same work, on their own data, with the same weights and the same past.
Nothing is shared between them except those two streams, which are read once anyway.

## Decision

The scratch memory, the vector unit and the attention unit exist twice: side A and side B. A position's
data has the same scratch address on either side. The command `LANE_MODE` (31), with the mode in bits
17:16 and all higher bits zero, says how later commands use the sides:

| Mode | Reads | Work | Writes |
|---|---|---|---|
| 0 both alike | A | A | both |
| 1 side A | A | A | A |
| 2 side B | B | B | B |
| 3 twin | each its own | both, in step | each its own |

In mode 3:

- `VECTOR_OP` runs on both sides. An error on either side is an error of the command.
- `STREAM_GEMV_Q16` takes the first half of its inputs from A and the second half from B, both from
  the same addresses, and writes the results the same way. The number of inputs must be even.
- `SEQ_ATTEND` names the position count of side B. Both sides take the same stream of keys and
  values; side A leaves out the last position, which is B's own.
- Loads write both sides. `SEQ_APPEND`, argmax, stores, gathers and snapshots read side A.
- Argmax always writes its result to both sides, so the next step finds the token on either.

The mode after reset is 0, in which the design behaves as one with a single side. A change of mode waits
for a background load, like any command that is not a stream.

## Consequences

- A step for two positions of one request costs one step, one more append and one more argmax.
- Positions of two requests share the weights and the vector work, not the attention stream.
- Results do not change: each side does what the single unit did, in the same order.
- One more scratch memory, vector unit and attention unit.

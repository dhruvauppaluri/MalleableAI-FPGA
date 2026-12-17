# ADR 0016 — Integer routing for sparse experts

Proposed for review. The product rejects reserved routing fields.

## Scope

Support routers with softmax renormalized over the selected experts.
Reject sigmoid routing, group limits, routing bias, capacity drops and
non-renormalized gates until separately specified. Require a dense Q16
router output with one signed word per expert and 1 ≤ k ≤ expert count.

## Arithmetic

Rank signed logits descending, using ascending expert ID on ties. Compare
before table lookup so rounded probabilities cannot change membership.
For each selected logit subtract it from the maximum in 33 bits. Round
this nonnegative difference divided by 256 to nearest, ties up, and clamp
to 4096. Fetch the ADR-0012 Q30 exponential at this index. Store the ID
and unnormalized weight at the corresponding rank. Sum weights once.
The maximum supplies 2^30, so division by zero is impossible.

For each component sum the selected expert Q16 outputs multiplied by
these weights without intermediate rounding. Divide once by the sum,
rounding ties away from zero. This conserves an identical expert output
exactly. For k ≤ 2^P the denominator needs P+31 unsigned bits and the
numerator P+63 signed bits. Add any shared branch separately with checked
Q16 addition. Reject invalid IDs and missing rows before any DMA.

## Adoption criteria

Check ties, table saturation, negative half-way cases and maximum widths
against the host oracle in sim/expert_router.py. Verify selected IDs,
per-expert traffic and outputs on a fresh checkpoint before enabling a
model. Keep indirect addresses, counters and command encodings reserved
until the routing contract is accepted and bounds checks exist in RTL.

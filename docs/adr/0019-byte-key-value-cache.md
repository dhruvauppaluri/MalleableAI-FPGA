# ADR-0019: Keys and values as bytes, a past token a cycle

Status: accepted for the F2 build with `KV8=1`, by the owner's instruction of 2026-12-23 to make
decoding much faster. The Q16 cache (ADR-0012) stays the contract of every other build, and its
regressions stay bit-exact. On the card since 2026-12-24:
[evidence](../v2/evidence/kv8-20261223/README.md).

## Why

A decode step on the card costs 5.67 ms and another 0.0197 ms for every past token: 151 tokens/s
at a mean context of 47 tokens, 51 at 700. The growing part is attention, and it waits for
arithmetic, not for memory. For each past token and key/value head the vector unit needs 22 cycles
(eight for the dot products, eight for the weighted sums, six for the weight). It takes 64 bytes a
cycle while the state engine can deliver 128 and its HBM ports 256.

A Q16 word is 32 bits. Bytes make an entry of 128 channels exactly one beat, and make 256
multipliers small enough to build.

## Number format

Channel c of head h in layer l has a constant shift e, one for keys and one for values, from 0 to
24. A Q16 word x is stored as `round(x / 2^e)`, ties away from zero, limited to 127 in size.

- **Constant shifts, not one scale per token.** Keys have a few channels about 85 times larger than
  the median one. A scale per token spends its range on them: 88.9% of next tokens agree with the
  floating-point model, against 99.0% with a scale per channel.
- **Powers of two, not exact scales.** They need no multiplier, and cost about half a point:
  97.6% against 98.1%, with 0.12% higher loss. (Floating-point model with only the cache changed,
  about 1,800 positions of development text, standard error near 0.35 points.)
- **Never clip keys.** Steps 15% too small lost 21 points. Calibration takes the largest value seen
  and adds 10%.

`tools/calibrate_kv8.py` makes the shifts from local texts.

**Correction, 2026-12-29.** The tool wrote value shifts in the rotary order of the keys, but values keep the checkpoint's order. The format and
arithmetic here are unchanged; the constants were wrong. Corrected shifts and their effect:
[evidence](../v2/evidence/cache-order-20261229/README.md).

## Arithmetic

[`compiler/kv8.py`](../../compiler/kv8.py) is the definition; `rtl/attention/kv8_unit.sv` matches it bit
for bit. For a query q (Q16 words) and packed keys k and values v:

1. `a = round(q 2^ek / 2^s)`, with the one shift s that brings the largest component to 16 bits.
2. `S_t = sum a k_t`, exact, and its maximum P.
3. `i_t = ((P - S_t) F) >> (44 - s)` with `F = round(2^20 / sqrt(d))`: the distance in units of 1/256.
   The weight is 0 from i = 4096, and otherwise `(A[i >> 6] B[i & 63] + 2^15) >> 16`, two 64-entry
   tables of exp with 16 fractional bits. The best token has weight 2^16 exactly.
4. `T_c = sum w_t v_tc` and `W = sum w_t`, exact.
5. One reciprocal `r = floor(2^(n+16) / W)`, n = floor(log2 W), and
   `y_c = ((T_c >> (n - 16)) r + 2^(31 - ev)) >> (32 - ev)`.

Every sum is exact, so the order and the width of the hardware cannot change a result.

## Hardware

- `kv8_unit` holds two queries. Each has 128 multipliers for the scores and 128 accumulators for
  the values. It takes a beat every cycle, so a head costs two cycles a past token instead of 22.
  Nothing after an accepted beat can stall.
- `VECTOR_OP` 19 (`kv_pack`) packs 16 words a cycle. The shifts are bytes in the scratch, loaded by
  `PREFETCH` behind the key projection.
- `SEQ_ATTEND` keeps its layout. Its table field holds the head's key shifts instead of the exponential
  table; the value shifts lie one packed entry further. At most two queries a command.
- The state engine is unchanged. It sees heads of `HEAD_DIM / 4` words, and one head is a beat.
- **Lane order.** Entries now arrive too fast for 4 KB stripes: 32 tokens would come from one port.
  Address bits 11:9 and 14:12 of the engine's accesses are exchanged, so 512-byte pieces rotate
  over the eight lanes, each still inside its own pseudo-channels. A cache therefore fills whole
  32 KB blocks. Only the state engine may write one; a `DMA_STORE` into it is not seen by the
  prefetch buffer.
- The vector unit loses its attention half (`ATTENTION=0`), with its score memory.

## Consequences

- `SEQ_READ` and `SEQ_WRITE` (recurrent state) are illegal in this build.
- The cache is a quarter of its size.
- The register block's version is 3. Programs do not run across versions.
- The next-token rule for acceptance is unchanged: at least 90% agreement with the floating-point
  model and at most 5% higher loss, on texts that neither calibration nor design has seen.

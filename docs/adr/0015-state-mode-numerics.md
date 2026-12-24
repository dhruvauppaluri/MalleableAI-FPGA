# ADR 0015 — Integer contract for STATE-mode mixers (convolution, gated DeltaNet)

Proposed (2026-12-15). Not accepted. A standalone host pilot is available. No mixer is enabled in product RTL. ADR-0012 stays the contract for every implemented operation.

## Context

ADR-0014's sequence state engine now keeps STATE slots: per layer and sequence, two copies of a fixed-size slot, with streaming read, strobed write-back into the uncommitted copy, commit and rollback (`rtl/memory/seq_state_engine.sv`, unit-tested in `sim/seq_state_engine_tb.sv`). The engine moves slots and does no arithmetic. Two V1 families need STATE layers:

- **LFM2:** short causal convolutions (three taps per channel) beside attention layers. The slot holds the last two inputs of each channel.
- **Qwen3.5:** gated DeltaNet layers beside gated attention. The slot holds one d_k × d_v state matrix per head and is read, updated and written back every token.

V1 ran both in FP32: "Convolution taps/ring and DeltaNet state already use FP32 on the device" (`docs/qwen35-diagnostic-site-map.md`). V2 is integer-only at run time (ADR-0012), so these mixers need an integer contract before any RTL depends on one.

## Proposal

1. **Convolution (LFM2).**
   - Inputs and slot entries are Q16, so the slot stores exactly what the reference produces.
   - Taps are Q30 constants prepared offline, like RoPE's tables.
   - Each output is round(Σ tap × input ÷ 2^30) with ties away from zero, and INT32 overflow fails closed.
   - The gates use the existing scaled operations.
   - This mirrors RoPE's arithmetic, and its bounds follow from the same argument.
2. **Gated DeltaNet (Qwen3.5).** The state is the open question:
   - Candidate A: Q16 state with a per-head Q30 decay. This is cheapest, but the decay accumulates rounding over long sequences.
   - Candidate B: a wider state (Q30 in 64 bits) with explicit rounding when it is read out. This doubles slot bytes.

   Both candidates are emulated against the FP32 reference on a fresh split before either is chosen. The repository's existing gates for Qwen-class models (at least 90% agreement, at most 5% NLL degradation) apply, and consumed held-out data is not rerun.
3. **Placement.**
   - Convolution is a new scaled vector subtype that reads its slot from the engine's stream and writes the updated slot back through `state_in`.
   - DeltaNet gets a recurrent engine: a matrix-vector unit over the streamed state that reuses `stream_gemv`'s INT8 × INT8 path only if candidate A's quantisation passes.
   - Neither shares arithmetic with the sequence state engine.
4. **Rollback.** One committed copy plus one shadow gives one step of rollback. Speculative decoding on STATE layers needs one snapshot per drafted token, so it stays out of scope until there is a speculative path.

## Consequences

LFM2 and Qwen3.5 (plan steps P6 and P7) wait on this ADR being accepted with its evidence. The engine side is ready: SEQ_CFG mode 2 (STATE), a slot of `capacity` words at `key_base` and `key_base + head_stride`, and the `state_*` ports. The top level ties those ports off until the compute engines exist.

## Standalone emulation convention

For the synthetic pilot only, inputs q and k arrive already normalized,
with the head scaling folded into q. Use signed Q16 q, k and v and
nonnegative Q30 decay and beta no larger than one. For fraction width F
(16 or 30) round decay × state back to F, then kᵀ × state back to F.
Subtract this prediction from v shifted to F, multiply by beta, and
round to F. Add the outer product of k and this correction rounded to F.
Round qᵀ × updated state directly to Q16. All divisions round nearest
with ties away from zero. Check signed 32-bit or 64-bit slot range at
each state write. Keep intermediate reductions wide. No selectable
personality changes until model-level gates pass.

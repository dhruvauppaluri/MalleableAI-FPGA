# ADR 0014 — Sequence state engine and parameterized HBM lanes

Accepted for implementation (owner direction, 2026-12-15). Implemented and verified in simulation on branch `claude/sequence-state-engine-plan`: FULL and WINDOW modes in the top level, STATE slots in the engine (top-level STATE operations wait for ADR-0015), HBM lanes, the lane fabric, the 512/256 adapter and the HBM benchmark. The command layout is in `docs/v2/SCALED_INTEGER_CONTRACT.md`. Nothing has run on F2.

## Context

V2 moves KV as Q16 words over the 32-bit `m_axi` port, with 32-bit addresses, and stages each head's whole history in scratch before attention. That does not scale past head_dim 8 or past a few hundred positions, and it has no place for the fixed-size convolution and recurrent state of LFM2 and Qwen3.5. AWS F2 exposes 32 native 256-bit AXI3 HBM channels at up to 450 MHz; AWS also provides a 512-bit AXI4 example with width, clock and protocol conversion. The plan is `docs/v2/SEQUENCE_STATE_ENGINE_PLAN.md`.

## Decision

1. **Sequence state engine.** A new block manages all per-sequence state in three modes per layer: `FULL` (growing KV), `WINDOW` (sliding-window ring) and `STATE` (fixed-size slot, double-buffered for commit and rollback). It stores, addresses, pages and streams state, and does no arithmetic. Attention, convolution and recurrence stay in their compute engines, which see read and write streams but never addresses.
2. **Commands.** New opcodes after 15: `SEQ_CFG`, `SEQ_OPEN`, `SEQ_CLOSE`, `SEQ_APPEND`, `SEQ_READ`, `SEQ_WRITE`, `SEQ_PREFETCH`, `SEQ_COMMIT`, `SEQ_ROLLBACK`, `SEQ_COPY`, `SEQ_SPILL`, `SEQ_RESTORE`, in the existing 128-bit format with tagged, fail-closed completions. The exact field layout is added to `docs/v2/SCALED_INTEGER_CONTRACT.md` before RTL depends on it. `DMA_STORE` and `DMA_LOAD` remain for non-state data.
3. **Memory lanes.** `HBM_LANES` (1–32) lanes, each either `LANE_256_AXI3` (native port, clock-domain crossing) or `LANE_512_AXI4` (width, clock and AXI4→AXI3 conversion). Each lane has an arbiter serving critical requests before prefetch. `axi_stream_reader`'s rules are kept: credit-based flow, 4 KB-safe bursts, fail-closed responses, no write interleaving.
4. **Parameters, not limits.** `ADDR_BITS` (at least 34; 37 with DDR4), `POS_BITS` (17, for 128K), `BLOCK_TOKENS`, `BLOCK_ID_BITS`, `LANE_DATA_BITS`, `LANE_PROTOCOL`, `LANE_OUTSTANDING`. Attention accumulator widths are restated as functions of `POS_BITS` and `HEAD_DIM` (for example, the sum of Q30 probabilities needs 30 + `POS_BITS` + 1 bits). The first verification gate stays at 4,096 positions.
5. **Reserved for MoE.** An indirect-addressing bit in `STREAM_GEMV_Q16`, a routing register range, an expert-table memory region, MoE values of the descriptor's MLP kind, and counter indices. Setting any reserved field returns a completion error until MoE is implemented.
6. **Counters.** `seq_read_beats`, `seq_write_beats`, `seq_k_repeat_beats`, `seq_starved_cycles`, `lane_busy_cycles[i]`, `lane_critical_wait_cycles`, added to `docs/v2/TELEMETRY.md`.

## Verification

With unchanged arithmetic, `make test-rtl` must pass unchanged, including every KV word comparison, for every lane count and both lane configurations. A standalone HBM benchmark measures bandwidth independently of the accelerator, first in simulation, then on F2 with owner approval for each paid action. Every RTL phase is followed by Vivado synthesis for the VU47P.

## Consequences

Scratch no longer holds KV history, so its size depends on activations only. `rtl/memory/kv_cache.sv` is retired. Prefill and decode share this design in V2; separate prefill hardware is a V3 decision. STATE-mode arithmetic for convolution and recurrence needs its own numeric ADR before LFM2 and Qwen3.5 depend on it.

## Accumulator bounds for longer contexts

Let P = POS_BITS, with indices 0 through 2^P − 1. A count that includes
the full capacity needs P+1 bits. For H = 128 or 256 and signed Q16 words,
each product has magnitude at most 2^62. The raw dot can reach positive
2^69 or 2^70 respectively (both operands at the negative endpoint), so use
at least 71 or 72 signed bits. Rounding after division by 2^16 bounds
the magnitude by 2^53 or 2^54. Multiplication by 94906266 or 67108864
then fits within magnitude 2^80. A signed 96-bit intermediate suffices.
After division by 2^30 the magnitude is at most 2^50, so subtracting
scores for table lookup requires covering both signs through 2^51.

With max subtraction each probability is at most 2^30 and one equals
2^30. The denominator lies in [2^30, 2^(P+30)] and needs P+31 unsigned
bits. Each component of the numerator has absolute value at most
2^(P+30) × 2^31, so P+63 signed bits suffice, including a positive
magnitude for division. Carry a guard bit when adding half the divisor
for rounding. At 4096 and 131072 positions respectively these bounds
give 43/75 and 48/80 denominator/numerator bits. The normalized result
lies between the minimum and maximum input values. These bounds apply
to two-pass softmax independently per query. They do not qualify larger
buffers, address ranges or the online approximation.

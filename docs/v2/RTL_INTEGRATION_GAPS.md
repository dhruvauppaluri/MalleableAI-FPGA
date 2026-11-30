# RTL integration gaps

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Verification update — 2026-11-29

Head dimensions 4 and 8 now have integrated RTL differential coverage, including full-head KV collection and RoPE pair indexing. Nonzero default/reconfiguration fixtures compare 1,448 words each, head8 compares 2,632. Passing integer-reference checks does not establish pretrained fidelity: the reference itself fails Stories260K quality. Per-row/activation scale-aware vector execution remains unimplemented.


At the pinned PR head, `malleable_accelerator_top` instantiated one
`int8_tiled_accumulator` and one postprocessor. Lane count and tile cap affect
dense traversal. The GEMM/GEMV mode field is stored and exposed without
selecting a distinct datapath. The advertised 2-, 4-, and 8-column profiles
cannot commit. Vector, attention, KV, INT4, scheduler, and telemetry modules
have separate benches. They do not form a transformer execution pipeline.

The new `v2_axi_top` independently instantiates a tiled accumulator per
matrix column and supports up to eight columns with sixteen lanes in GEMV.
An active column count enables a contiguous prefix of instantiated columns.
The remaining columns take zero operands and receive no start or tile
handshake. Partial final row groups disable out-of-range columns. Each
enabled column reads different weights, accumulates its own INT32 result,
and retires into the corresponding scratch address. The controller changes
configuration between commands. Icarus verifies independent outputs and
cycle scaling at 1, 2, 4 and 8 active columns in the same elaborated design.

| Hardware command v1 | Opcode | Payload bits, low to high |
| --- | --- | --- |
| CONFIG_UPDATE | 1 | `[47:16]` kind-7 word with physical column and lane counts, GEMV mode and tile cap 0 |
| DMA_LOAD | 2 | `[47:16]` AXI byte address, `[63:48]` scratch word index, `[79:64]` count |
| GEMV | 3 | Five 16-bit fields from bit 16 for activation, weight and output word indices, output rows and input columns |
| DMA_STORE | 4 | Same layout as DMA_LOAD |
| SYNC | 5 | Zero payload |
| PREFETCH | 6 | Same layout as DMA_LOAD, with asynchronous completion |
| VECTOR_OP | 7 | `[23:16]` subtype 1 for signed INT32 argmax, three 16-bit fields from bit 24 for input index, token index and element count |
| VECTOR_OP | 7 | Subtype 2 uses the same range fields for INT32-to-packed-INT8 requantization, with `[102:72]` positive multiplier and `[108:103]` shift |

Additional descriptors use opcode 7 subtypes 3 (embedding), 4 (per-channel
RMSNorm), 5 (RoPE), 6 (saturating residual) and 7 (SwiGLU). Opcodes 8,
9 and 10 execute streaming attention, cache write and cache read. These
commands encode 16-bit scratch word addresses at bits 24, 40, 72 and 88,
and a 16-bit count at bit 56. See the encoder for each operator's range
contract. GEMM opcode 11 extends the GEMV payload with a 16-bit batch count
at bit 96. It reuses one matrix across consecutive packed activation
vectors and writes row-major signed INT32 results.

Opcode uses bits 7:0, completion tag uses bits 15:8, and reserved bits are
zero. An input handshakes on command valid and ready. A tagged completion
stays valid until accepted. A prefetch can overlap an independent GEMV and
its completion may follow that GEMV's completion. SYNC waits for all prior
transactions and completions. The controller blocks ranges that overlap
an in-flight prefetch. A failed descriptor halts dispatch until reset;
an already issued independent command may still retire. The encoder
verifies scratch-word initialization and bounds across the program. The
hardware checks dimensions, bounds, output aliasing, reserved bits, and
supported configuration. Raw command producers must honor initialization
dependencies.

The compiler lowers the batch-one decode graph's vocabulary projection and
optional signed argmax into real commands. The logits are raw INT32. Greedy
ties choose the lowest index. The host provides the hidden state for this
slice and receives logits and an optional token ID through AXI. A 16-bit
descriptor and finite scratchpad cap the resident vocabulary and require
tiled reduction for a large checkpoint.

GEMV output can be requantized with the dense ties-away rounding and
saturation contract and consumed directly by the next GEMV. The final
packed word zero-fills unused high bytes. The controller test checks
this composition through external memory readback. The first version
supports one multiplier and shift per command, with zero bias.

The compiler-generated batch-one program now runs embeddings, per-channel
RMSNorm, Q/K/V, RoPE, causal GQA, residual, SwiGLU and all projections.
KV entries occupy head-major scratch ranges. The driver sequences commands
and checks tagged completion. The chip feeds its own argmax ID into the
next embedding operation. It retains KV across legal column and lane
changes. The diagnostic fixture compares every packed operator boundary
and both layers' final KV contents.

Remaining scope includes wider attention heads and Q/K head normalization,
device-side command fetching, pretrained tensor layouts, mapped scratch
storage, and scheduling whole-prompt GEMMs. The existing public
`generate()` path still uses the host integer engine.

## Pinned checkpoint RTL smoke result

`make test-v2-checkpoint CHECKPOINT=/path/stories260K.bin` passed under Icarus 12: three prompt positions plus one autoregressive position, 1,026 reference words checked (two vocabulary-logit vectors and selected IDs). Uses 32,768 scratch words, 131,072 mock AXI words and HEAD_DIM=8. Per-position simulated cycles: 75,000; 66,850; 76,998; 77,115. This is a limited integer-contract smoke test, not a full layer-by-layer checkpoint differential or quality acceptance. No pretrained randomized-backpressure campaign is claimed. See [RTL log](evidence/checkpoint-20261129/checkpoint-rtl.log).

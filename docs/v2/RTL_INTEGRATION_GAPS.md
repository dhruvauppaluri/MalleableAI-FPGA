# RTL integration gaps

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

GEMM, ATTENTION, CACHE_READ, CACHE_WRITE, graph lowering for Q/K/V and MLP,
and vector operations other than argmax and requantization remain open. The
attention, normalization, quantization and KV modules remain separately
verified. Device-side program fetch, token feedback and KV persistence
across integrated runtime configuration changes remain open.

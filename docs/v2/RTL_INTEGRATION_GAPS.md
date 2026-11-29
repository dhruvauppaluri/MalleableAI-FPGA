# RTL integration gaps

At the pinned PR head, `malleable_accelerator_top` instantiated one
`int8_tiled_accumulator` and one postprocessor. Lane count and tile cap affect
dense traversal. The GEMM/GEMV mode field is stored and exposed without
selecting a distinct datapath. The advertised 2-, 4-, and 8-column profiles
cannot commit. Vector, attention, KV, INT4, scheduler, and telemetry modules
have separate benches. They do not form a transformer execution pipeline.

The new `v2_axi_top` separately wires the existing tiled accumulator and
configuration decoder to a serial command controller and AXI word DMA. It
executes packed INT8 × INT8 GEMV with raw signed INT32 results. The legacy
top continues to cover dense requantization. Weight scale and bias, bank
ownership, multiple columns, GEMM, vector heads, full transformer execution,
device-side instruction fetch, and autoregressive feedback remain open.

| Hardware command v1 | Opcode | Payload bits, low to high |
| --- | --- | --- |
| CONFIG_UPDATE | 1 | `[47:16]` kind-7 word with columns 1, GEMV mode and tile cap 0 |
| DMA_LOAD | 2 | `[47:16]` AXI byte address, `[63:48]` scratch word index, `[79:64]` count |
| GEMV | 3 | Five 16-bit fields from bit 16 for activation, weight and output word indices, output rows and input columns |
| DMA_STORE | 4 | Same layout as DMA_LOAD |
| SYNC | 5 | Zero payload |

Opcode uses bits 7:0, completion tag uses bits 15:8, and reserved bits are
zero. An input handshakes on command valid and ready. A tagged completion
stays valid until accepted. Command execution is serial, so SYNC sees all
prior transactions retired. A command error halts dispatch until reset.
The encoder verifies scratch word initialization and bounds for the whole
program. The hardware validates dimensions, bounds, output aliasing,
reserved bits, and supported configuration. Command producers must honor
the initialization dependencies. The round-trip bench drives emitted words
through RTL and checks actual data and traffic.

PREFETCH, GEMM, ATTENTION, VECTOR_OP, CACHE_READ, and CACHE_WRITE remain
logical instructions. Their hardware encodings and completion semantics are
pending. A future profile with independent matrix columns needs per-column
tile sequencing and accumulators, masked writeback and legal capability
advertising. Verify 1/2/4/8 active columns and partial tiles before updating
the compiler target.

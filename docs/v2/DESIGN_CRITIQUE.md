# V2 design critique — 2026-11-30

This critique covers the design of `v2/pr13-verified-integration` at
`54ebbf6` (see `AUDIT_20261130.md` for the evidence-level audit). The
question is whether the architecture is the right shape for
memory-bound transformer decode on AWS F2. It is not yet. Below are the
problems, ordered by performance impact, and what this branch does
about each.

## 1. Matrix columns are parallel in the wrong dimension

`v2_axi_top` instantiates `MATRIX_COLUMNS` dot engines, and each
computes a different **output row**. Each column therefore needs its own
weight row, so N columns demand N× the weight bandwidth. In batch-1
decode, weight bandwidth is exactly the resource that is short. Adding
columns can only help while the weights are already on chip, which is
never true for a real model.

The right structure for decode is:

- **Lanes match memory width.** One weight beat (32/64 INT8 values for
  a 256/512-bit HBM port) is consumed per cycle. No more MACs are
  needed than bytes arrive.
- **Parallel units index tokens, not rows.** Each weight beat is
  broadcast to T activation vectors, which gives T× weight reuse for
  prefill or batched decode at the same bandwidth.

**Action:** a new streaming matrix engine (`rtl/compute/stream_gemv.sv`)
with lanes equal to the stream width and a runtime token count. The old
column array stays for regression only.

## 2. Every weight passes through the scratchpad

Each projection is `DMA_LOAD weights → scratch → GEMV → scratch`. That
doubles on-chip traffic and requires scratch to hold the largest
matrix: the LM head is `vocab × d / 4` words, which for Qwen3-0.6B is
about 39M words. It also leaves no path from HBM straight into the MACs.

**Action:** the streaming engine reads weights from its own wide AXI
read port and never writes them to scratch.

## 3. The whole embedding table lives in scratch

The lowering copies `vocab × d` embedding words into scratch at start
because the next token id is only known on the device. That works for
vocab 512. It is impossible for vocab 151,936.

**Action:** a `DMA_GATHER` command reads the token id from scratch,
bounds-checks it, and fetches only that embedding row.

## 4. The memory port is narrow and serial

`axi_word_dma` has one 32-bit port and one burst in flight. It waits for
`rlast`/`bresp` before issuing the next burst, so latency is never
hidden.

**Action:** `rtl/memory/axi_stream_reader.sv` is a parameterised
256/512-bit read master. It keeps up to N bursts outstanding against
reserved FIFO credit, never crosses 4 KB, and fails closed on SLVERR or
DECERR.

## 5. The "malleable" knobs do not move performance

Runtime `active_lanes`/`active_columns` only operand-isolate units:
there is no clock gating and no reallocation. Fewer lanes are never
faster, and the measured scaled run shows 95% of cycles independent of
columns. The `exec_mode` and `tile` fields are validated but not
stored.

The adaptive levers that matter in this design are memory-side:
- token batching per weight pass
- weight residency versus streaming per layer
- prefetch depth/order across HBM channels
- KV placement

**Action:** keep the configuration word for compatibility, but make
token count a per-command runtime parameter of the streaming engine.
Re-centre the "malleable" claim on memory decisions in the docs.

## 6. The host drives every command

Each 128-bit command needs a host handshake and a completion. A
single-token Stories step is about 300 commands. On F2, each would cost
a PCIe round trip (roughly a microsecond). That host overhead exceeds
the arithmetic of a small model several times over.

**Deferred to P5:** a command ring in device memory with on-device
fetch and only end-of-token interrupts. This is listed first in
`NEXT_STEPS.md` after P0–P3.

## 7. The scratchpad cannot map to FPGA RAM

`reg [31:0] scratch[]` has about 50 combinational read ports and
several write ports. Vivado will build it from LUTs and flip-flops, or
fail. Restructuring it in place without first removing the weight and
embedding traffic (items 2–3) would mean banking a memory that is
mostly the wrong contents.

**Action this round:**
- Remove weights and the embedding table from scratch (items 2–3); for
  the synthetic fixtures this shrinks scratch by more than half (see
  `PERFORMANCE_EXPERIMENTS.md`).
- Make every new memory synchronous-read and byte-enable written so it
  infers block RAM.
- Record the banking plan for the remaining activation/KV/table scratch
  as the next P2 step rather than retrofitting it here.

## 8. There are two arithmetic ISAs

Legacy vector subtypes 1–10 implement the per-tensor contract that fails
pretrained quality (0/244). Scaled subtypes 11–16 implement ADR-0012.
Both are wired into the same top, and `generate()` still uses the
failing one.

**Action:** `generate()` uses the scaled contract or refuses. Legacy
opcodes remain only as regression coverage.

## 9. Dynamic activation quantisation is a serial pre-pass

Every GEMV is preceded by `SCALED_QUANTIZE`, which scans the vector
element by element for its max before packing. That costs `d` cycles
per projection, small next to weight streaming at Qwen scale.

**Deferred:** fuse the max into the producing vector operation.

## 10. Tables sit in general scratch

The 4,097-word exp table and per-token RoPE coefficients are copied
into scratch through the narrow DMA.

**Deferred:** exp table to a dedicated ROM; RoPE coefficients generated
or ROM-indexed by position.

## 11. The analytical compiler is a separate world

`compiler/{frontend,passes,scheduling,cost_model}` never produce an
executable program, and the cost model undercounts GEMV by about
1000×.

**Action:** the analytical numbers are labelled `analytical_cycles`.
The authoritative performance source becomes the RTL counters (item 12).
The cost model must be recalibrated from those counters before it
drives any decision.

## 12. There is no telemetry on the V2 top

`v2_axi_top` has no counters, so no scheduling, roofline or SSM work can
use hardware data.

**Action:** P3 adds free-running counters and a `COUNTER_SNAPSHOT`
command that copies them into scratch, from where `DMA_STORE` exports
them.

## 13. The SSM work is premature

The existing study has a dominant action (8 columns) and 20 test
decisions. Until items 1–6 create real trade-offs and item 12 produces
data, learned control has nothing to decide. The plan is in
`AUDIT_20261130.md` §5.

## What is good and is kept

- **The ADR-0012 scaled contract.** It holds per-row weight scales,
  dynamic INT8 inputs and Q16 vectors, fails closed on overflow, and
  passed a fresh quality gate. Its arithmetic is unchanged by this work.
- **The differential test strategy.** Every observable tensor, the KV
  cache and token ids are compared bit-exactly against the host
  reference under randomised AXI backpressure. All new hardware is held
  to the same tests.
- **Fail-closed command validation and tagged completions.**
- **GQA history sharing:** one KV-head history load serves all query
  heads in its group.

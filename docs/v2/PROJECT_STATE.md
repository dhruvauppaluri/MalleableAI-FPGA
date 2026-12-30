# V2 project state

## 2026-12-30, evening · Qwen3-1.7B with its own guessers: 188.1 tokens/s, 1.58x, on the same chip image

[E27](workload-guessers/LOG.md). 60 real chats, three runs: 188.1 tokens/s against 119.1 without guesses, all 28,228 answer tokens equal the exact reference. Copies alone give 1.12x there and 1.14x on the small model.
Power measured again, because the first figures held idle time: 107 against 70 mJ of core energy an answer token, 35% less.

## 2026-12-30 · Corrected cache scales on the card, standard tests, and Qwen3-1.7B on the same chip image

[E24](workload-guessers/LOG.md), [evidence](evidence/corrected-card-20261230/README.md). The byte cache's value scales had been in the wrong channel order; fixed, and everything measured again (delivered tokens). **60 real chats 554.3 tokens/s, 1.69x**, as before the fix.
**Spec-Bench 519.5, 1.71x; GSM8K 652.2, 1.89x, and 60.0% right against the original's 61.6%** (56.5% before). Simulated users 545.3 (554.9 before). [ADR-0029](../adr/0029-split-feed-forward.md) runs **Qwen3-1.7B** without a new image: 124.8 tokens/s,
133.8 with copied guesses; it has no guessers yet. Every answer token equals the exact reference.

## 2026-12-29 · 558 tokens/s for people it never saw: one program stays on the card and serves every request

[ADR-0028](../adr/0028-resident-program.md): no compile and no 1.2 GB load per request, and a chat keeps its conversation in the cache. Same chip image. **On the card:** one load of 4 s for everything, later turns of a chat begin after
40 ms instead of 513 (six chats), and after **5 ms** when the message is read while it is typed (eighteen people, typing played back). On eighteen people nothing was tuned on (72 chats): **557.6 tokens/s, 1.76 times no guesses** (317.2), all 31,955 answer tokens equal to the exact reference. The eight easiest tasks
reach 774, the easiest (counting) about 900; with every guess right this image would give 840 on the people. Following the person gives +1.4% there, another person's word list +0.1%. Details: [E19 to E22](workload-guessers/LOG.md).

## 2026-12-29 · The guessers follow the person: 5% faster over realistic sessions, same chip

[Card run](evidence/following-guessers-20261229/README.md): new guesser weights, a word list that changes between requests with what the person does, and a table that chooses the kind of step. 538.9 to 565.8 tokens/s over 72 requests of six simulated
people (+5.0% [+4.0, +6.0]), +4.7% right after a change of subject; 596.3 to 605.6 on the 42 usual texts. The headline of 667 tokens/s on eight usual texts does not change. 1,524 stress runs, 204,121 tokens, none wrong.
Context: 387 tokens/s at 1,024 tokens, 315 at 2,048, 182 at 4,029; the limit is 4,096 and the first token then takes 8 s.

## 2026-12-26 · 667 tokens/s with three lanes, 1.62 times plain decoding on prompts it never saw

[Three lanes and a second guesser](evidence/three-lanes-20261226/README.md) (interface 7, [ADR-0027](../adr/0027-three-lanes.md)): 667.5 tokens/s on the
eight usual texts, from 540.8 with two lanes, and 578.0 on twelve new prompts, from 514.2. Without guesses the same texts run at 348.0 and 357.8.
Every token equals plain greedy decoding. The image meets 250 MHz with 0.000 ns to spare and uses 75% of the DSPs.

For comparison, an NVIDIA RTX 5070 Ti Laptop GPU writes [469 tokens/s without guessing](evidence/gpu-5070ti-20261226/README.md) (8 bits, llama.cpp): the card with
its guessers is 1.42 times that on the usual texts and 1.23 times on the new prompts, and 0.74 times without guesses. Guessing on the GPU has not been measured.

## 2026-12-24 · 492 tokens/s with the final guesser, 1.30 times on prompts it never saw

[The final guesser](evidence/final-guesser-20261224/README.md), trained on more kinds of text and nine languages, on the same
image: 491.9 tokens/s on the eight usual texts (1.51 times no guess), 446.3 on ten other kinds (1.33), and 435.9 (1.30) on
twelve prompts that were fixed before its training and run once. Every token equals plain greedy decoding. The two-stage head has a basis
fitted to those languages and differs from the full head in 2 of about 4,800 tokens. A stress test of 1,434 runs and 230,069 tokens found no
wrong token; with only right guesses the design would reach 598.5 tokens/s, with only wrong ones 296.2.

## 2026-12-24 · 485 tokens/s on the F2 card, with the chip guessing its own next token

[Two lanes with the guesser](evidence/two-lane-guesser-20261224/README.md): the same eight real texts,
485.3 tokens/s over all of them, from 248.2 on the one-lane image, every token equal to plain greedy
decoding. On that image one position a step gives 325.8 tokens/s; the guesser and the second lane make
it 479.1 (1.47 times), copied guesses 485.3. A step with a guess costs 9% more time and gives 1.58 tokens.
On ten prompts of kinds the guesser was not trained for it gives 1.19 times (1.24 with copies), and in German it loses 4%:
training on broader text is next, and needs no new image.

## 2026-12-24 · 248 tokens/s on real texts on the F2 card

[Byte cache and four inputs on the card](evidence/kv8-20261223/README.md): eight real prompts, 160
generated tokens each, 248.2 tokens/s over all of them, from 135.0 with the same weights and a 32-bit
cache and 107.1 with the first design. All 293,161,779 checked words equal the integer reference. A past
token now costs 0.0018 ms a step, from 0.0197 ms, so the speed hardly falls with length (258.7 at 16
prompt tokens, 233.9 at 243). The 32 + 32 run gives 264.9, from 213.8. With guesses computed beforehand it is 272.4, without the time to make
them. The two-lane image above guesses on the card itself.

## 2026-12-23 · 151 tokens/s on the F2 card

[Wide engine on the card](evidence/f2-wide-20261223/card/README.md): Qwen3-0.6B, 28 layers, 32
prompt and 32 generated tokens, 151.3 tokens/s, first token 151.3 ms, every checked word equal to
the integer reference. The speed falls with the context: 122 tokens/s at 128 tokens, 93 at 256
and 51 at 700, the last from a run of 672 prompt and 64 generated tokens.
Matrix work is now 65% of a step, so attention is the next limit. The design
[meets 250 MHz after routing](evidence/f2-wide-20261223/README.md) in AWS's shell.

## 2026-12-23 · Learned scheduling, measured

[Experimental log](../paper/ssm-scheduler/experimental_log.md). With costs from the card, no
learned model beats a simple rule at scheduling requests, and at most 2.2% was available. Learned
guesses of the next token would add 3.1 to 3.4%, 2.1% more than copied guesses, if they cost no
time; at the host's measured 0.95 ms they lose 3 to 4%. The SSM ties the GRU and is 0.1% ahead
of a head without memory. Eight unseen prompts on the card confirm the gain without host time:
+3.2% for the SSM and the GRU, +3.1% for the head. A queue rule saves 8.5% against the best fixed
setting on bursty traffic, and nothing on long or steady traffic.

## 2026-12-23 · Qwen3-0.6B runs on the F2 card

[Card results](evidence/f2-card-20261223/README.md): all 28 layers, 18.1 tokens/s decode at
32 prompt and 32 generated tokens, every captured word equal to the integer reference. The
matrix engine is busy for 85% of a decode step and never waits for weights. The image comes
from the [first shell build that met 250 MHz](evidence/f2-shell-20261223/README.md).

## 2026-12-22 · F2 shell in simulation

[Shell, host bridges and card driver](handoffs/39-f2-shell.md) around the core, checked bit
for bit in simulation, including the real host driver. No image exists and nothing has run
on a card.

## 2026-12-22 · Core meets 250 MHz after routing

[Stage 1n](handoffs/38-timing-250mhz.md) (2835e48) closes at 4 ns with +0.006 ns, out of
context and without the shell. The later stage 1o (5a877a0) missed by 0.363 ns after routing.
Decode costs 10.7% more simulated cycles than Stage 1c on the Stories260K shape.

## 2026-12-22 · Stage 1c pipelines

[Accumulator, divider and legality pipelines](handoffs/37-stage1c-pipelines.md).
Qwen3-size WNS at 4 ns: -6.856 ns (Stage 1), -3.448 ns (1b), -1.466 ns (1c with
UltraRAM scratch), post-synthesis. LUTs 17%, block RAM 29%, UltraRAM 10%.
Bit-exact, at +2.90% decode cycles on the Stories260K shape and +0.07% at Qwen3 shape
against Stage 1.

## 2026-12-22 · Stage 1b structural cuts

[Registered command decode, gather and scaled write port](handoffs/34-registered-decode.md),
[append beats built from lines](handoffs/35-append-beats.md), and
[attention sums in LUTRAM with an optional UltraRAM scratch](handoffs/36-qwen-memories.md).
Bit-exact, at +1.46% decode cycles on the Stories260K shape and +0.03% at Qwen3 shape.

## 2026-12-19 · F2 Stage 1 synthesis and timing

Vivado 2025.2 OOC on the F2 instance (VU47P, 4 ns). Post-synthesis WNS at the
decoder size went from -7.20 ns to -4.70 ns: [pipelined vector RoPE](handoffs/30-timing-rope.md),
[region bounds at config time](handoffs/31-timing-region.md),
[pipelined attention scores](handoffs/32-timing-score.md) and
[a registered borrowed span](handoffs/33-timing-borrowed.md). All bit-exact
(`make test-rtl` 213 PASS each). The [Qwen3-size build](evidence/f2-qwen-20261218/README.md)
uses 40% of LUTs and 67% of block RAM before the shell. Remaining blockers:
[pre-place-and-route bottlenecks](F2_PRE_PNR_BOTTLENECKS.md). No place and route,
shell or board run yet.

## 2026-12-17 · Local verification

[Full handoff](handoffs/29-validation.md) and [plan audit](LOCAL_PLAN_AUDIT.md).
The independent precision experiment passed at 95.97% agreement.
Production retains Q16. The [28-layer comparison](handoffs/26-traffic.md)
measured 18,748,377 simulated decode cycles with corrected projections.

## 2026-12-17 · Simulator transport

[Load, execute, poll and collect](handoffs/20-transport.md) work with the
direct and ring front ends. Both return results without reference inputs.

## 2026-12-17 · Command overlap

[Two outstanding tags](handoffs/19-ring.md) preserve prefetch overlap
when the command ring drives the decoder.

## 2026-12-17 · Host migration layout

[SequenceImage](handoffs/17-image.md) plans disjoint layer images for
the 37-bit memory model and validates restore geometry.

## 2026-12-17 · Grouped query reuse

[Up to eight queries](handoffs/16-grouped.md) now consume one KV history.
Both registered score banks share the original two query read ports.

## 2026-12-17 · Sequence migration

[Spill and restore](handoffs/15-migration.md) move committed KV histories
between paged HBM and a simulated DDR window in a 37-bit build.

## 2026-12-17 · Direct snapshots

[STATE copies](handoffs/14-snapshot.md) can run without scratch space.
A failed transfer leaves both committed banks unchanged.

## 2026-12-17 · Shared histories

[SEQ_COPY](handoffs/13-prefix.md) aliases committed KV prefixes and routes
private suffixes to the child reservation.

## 2026-12-17 · Paged prefetch

[Mapped key hints](handoffs/12-paged-hints.md) are opt-in for FULL layers.
The small synthetic schedule saved about 0.24% of simulated cycles.

## 2026-12-17 · Speculative history

[Eight draft positions](handoffs/11-tail.md) can be read, committed or
discarded independently per layer. The compiler exposes explicit commands.
Automatic draft generation and acceptance remain outside the decoder.

## 2026-12-17 · Paged attention

[The block table](handoffs/10-paged-attention.md) now serves interleaved
FULL and WINDOW sequences through the decoder command port. The latest
[28-layer counters](handoffs/09-qwen-vector.md) use contiguous storage.

## 2026-12-17 · Vector arithmetic

[Vector outputs](handoffs/08-vector.md) extend the [reciprocal pipeline](handoffs/07-reciprocal.md)
to adjacent elements. The older restoring divider and single-element
retirement descriptions below are historical.

## 2026-12-17 · Qwen3 prefetch

[Full comparison](handoffs/06-qwen-prefetch.md) shows 517 fewer wait cycles and unchanged decode cycles. Hints remain opt-in.

## 2026-12-16 · Lane ordering

[Bounded proofs and delayed write responses](handoffs/05-lane-ordering.md) cover the standalone width adapter and multi-burst reader.

## 2026-12-16 · Page storage

[Page AXI simulation](handoffs/04-page-axi.md) covers two independent memory ports and fault recovery. Decoder translation remains open.

## 2026-12-16 · Sequence prefetch

[Opt-in prefetch](handoffs/03-prefetch.md) reduces simulated attention waits at equal traffic in two configurations.

## 2026-12-16 · STATE transport

[Whole-slot transfers and snapshots](handoffs/02-state.md) now run through
the command port. The top validates slot capacity and both external copies.
The compiler can preserve a committed snapshot in an independent descriptor.

## 2026-12-16 · Four-token corrected prefill

[Local expansion evidence](evidence/local-expansion/README.md) covers
the full 28-layer checkpoint with lossless compact tied lookup and
128-byte streams. All 5,288,030 expected words matched. Separate
attention fixtures reached 32K. The command ring drives the same decoder
in simulation. Paging, reciprocal arithmetic, routing and STATE candidates
have standalone tests and await product integration.

## 2026-12-16 · Qwen3 scaled decoder

The scaled path supports independent attention width, per-head half-split
RoPE conversion, tied checkpoint import, and tiled vocabulary projection
with 32-bit feedback. The [corrected projection](evidence/qwen3-correction/README.md) passed the
fresh host gate with 1,203 of 1,245 predictions matching. It trades extra
weight storage and projection passes for quality. See [baseline evidence](evidence/qwen3-q16/README.md)
and [current limitations](KNOWN_ISSUES.md).

## 2026-12-15, sequence state engine and HBM lanes

- **The KV cache has left scratch.** `seq_state_engine` keeps it in external
  memory with per-layer descriptors and streams one KV head's history into
  the attention unit, which now stalls on an empty stream without changing
  state. Bit-exact everywhere the staged path was, plus attention up to 4,096
  positions. Decode at 48 positions: 7,058 → 4,266 cycles per token nominal,
  13,896 → 4,743 congested; narrow-port reads 12,704 → 416 bytes per token,
  no longer growing with context.
- **Sliding windows** (`layer_types`, `sliding_window`) through WINDOW rings
  sized for batched prefill; local/global decoders verified.
- **STATE slots** (two copies, commit, rollback) in the engine; compute
  engines wait for ADR-0015.
- **HBM lanes:** weights and state striped over 1–32 AXI ports
  (`HBM_LANES`, `LANE_STRIPE`, `LANE_MAX_BURST`, local addressing), the lane
  fabric, the 512-bit AXI4 → 256-bit AXI3 adapter, and `hbm_bench`.
  Bit-identical for 1–32 lanes.
- **Wider heads:** HEAD_DIM 4–128 (score scale round(2^30/sqrt(d))), and
  Qwen3-style QK-norm lowered to per-head scaled RMSNorm.
- Evidence: `evidence/seq-engine-20261215/`. No Vivado run, no F2.

## Current — 2026-12-03, banked scratch and the product build (M3)

- **Scratch is a banked memory** (`rtl/memory/scratch_mem.sv`): 8 banks, one write
  port per bank, one replica per read port, all reads still combinational. At the
  decoder's size Yosys sees 72 memories of 1536x32 (1R1W), where the old design
  was one register array with about 19 read ports and 9 writers that Vivado built
  from flip-flops. Estimated cost is about 69k LUTs of distributed RAM plus 19k of
  read logic (about 7% of the VU47P). Unverified until Vivado is re-run.
- **One write bus.** Compute writers win; a DMA beat waits one cycle (`RREADY` low)
  only when it collides on a bank. FSM writes are staged for a cycle.
- **`LEGACY_OPS` (default 0) selects the product build.** It omits the column
  GEMV/GEMM, the legacy vector and attention operations and their opcodes; the
  product synthesises to the same size for any column count. `LEGACY_OPS=1`
  keeps the regression programs running.
- Zero cycle cost on the decoder benchmark (decode 29,283, time to first token 144,852).
- New: `scratch_mem` randomised test, `make test-v2-product` (and a check that the
  product build rejects legacy opcodes). Evidence: `evidence/scratch-banking-20261203/`.

## Current — 2026-12-03, `stream_gemv` restructured for FPGA mapping (M2)

- Activation storage is 32 memories of 128x32 (one read and one write port each)
  instead of four 128x256 memories with dynamic sub-word writes. Vivado built
  the old form from 1,024 one-bit-wide RAMB18s; a tool should now use about 32.
  Unverified until Vivado is re-run.
- The 8x8 products are explicit registered multipliers (`use_dsp`) feeding a
  registered two-level adder tree, instead of 128 multiplies and a 32-input
  adder in one cycle. The scale restoration is a four-stage registered pipeline.
- Result queue depth is 8, with space accounted for every pipeline stage, and a
  simulation-only guard fails on a true queue overflow.
- Yosys proxy for `stream_gemv` alone: about 9.5k LUTs -> about 4.8k, LUTRAM gone.
- Cost: decode +0.7% cycles, time to first token +0.2%.
- New tests: shape sweep with and without stalls, extreme scales and steps,
  invalid scale metadata. See `evidence/stream-gemv-20261203/`.

## Current — 2026-12-03, exact division (M1)

Vivado found the vector unit's per-element 96-bit divisions on a 75 ns
path (`evidence/f2-ooc/`). They are replaced, with identical results, by:

- rounding shifts for constant powers of two;
- a multiply by `ceil(2^39/127)` for the quantisation step (exhaustively
  checked over all 2^32 inputs, `sim/exhaustive_recip127.c`);
- `div_seq`, a sequential restoring divider, for the once-per-vector RMS mean;
- `div_pipe`, a pipelined restoring divider (one result per clock), for the
  quantise, RMS-scale, SwiGLU sigmoid and attention-output stages.

Fault ordering is unchanged: elements before a failing one are written, the
rest are not (`+arith_faults`, passes on both the old and new RTL).

Verification (`make test-v2-arith`, part of `make test-rtl`): divider unit
tests, 3,000 random extreme-value cases against the Python reference (seven
injected mutants all caught), and every existing decoder fixture bit-exact.

Cost: decode +10% and time to first token +18% in cycles, from pipeline
fill. Clock-rate benefit is not measured until Vivado is re-run.

## Current — 2026-11-30, second pass (fused scales, vector lanes, prefill batching)

- **`STREAM_GEMV_Q16` (opcode 15).** Row scales travel in the weight
  stream (one beat per 8 rows), and `stream_gemv` writes restored Q16
  values using the exact subtype-10 rounding and failure rules.
- **Vector lanes.** `VECTOR_LANES` (default 4) widens the quantise max
  scan, RMS sum of squares, residual adds and the attention dot/value
  loops. Results are identical at 1/4/8 lanes (`make test-v2-lanes`).
- **Prefill batching.** Up to 4 prompt tokens share each weight pass and
  one KV-history load, and every position keeps its bit-exact
  observations.
- **Measured** on an 8-token Stories260K-shaped prompt, comparing the
  staged path with the current one (numbers before the exact-division
  change were 756,187 → 122,934 and 93,960 → 26,356):
  - Time to first token: 777,875 → 144,852 cycles.
  - Decode: 96,671 → 29,283 cycles/token.
  - Decode under memory pressure: 257,273 → 42,218.
  - Evidence: `evidence/stream-gemv-20261203/results.json`.

## Current — 2026-11-30 (weight streaming, telemetry, P0 cleanup)

The audit and design critique are in `AUDIT_20261130.md` and
`DESIGN_CRITIQUE.md`. Items P0–P3 from the audit are done on this branch:

- **P0, evidence and paths.**
  - `generate()` runs the ADR-0012 scaled INT8 contract or refuses with
    the reason. The legacy per-tensor engine is regression-only.
  - The analytical metric is renamed `analytical_cycles`.
  - `make test-rtl` includes the scaled and streaming decoders.
  - The `int'` casts that broke Yosys 0.33 are removed.
  - Acceptance audit note:
    `evidence/scaled-acceptance/AUDIT_NOTE_20261130.md`.
  - The archived Stories260K fixtures were replayed bit-exactly.
- **P1, memory path.**
  - `axi_stream_reader`: a 256-bit AXI read master with up to 4 bursts in
    flight, credit-based so RREADY never drops, 4 KB-safe, and fail-closed
    on SLVERR/DECERR.
  - `stream_gemv`: lanes equal stream bytes, one weight pass shared by up
    to 4 tokens, exact INT32 results.
  - New commands `STREAM_GEMV` (12), `DMA_GATHER` (13) and
    `COUNTER_SNAPSHOT` (14).
  - `compile_scaled_decoder(..., stream_bytes=32)` lowers every projection
    to `STREAM_GEMV` and each token's embedding to a gather.
  - Stories260K-shaped decode: 96,935 → 36,118 cycles/token, and
    253,855 → 53,372 under memory pressure.
- **P2, on-chip memory.**
  - Weights and the embedding table no longer occupy scratch: 47,974 →
    7,014 words for that shape.
  - The new activation banks are one-read/one-write synchronous memories,
    and Yosys infers them as RAM.
  - The remaining multi-port scratch (activations, KV history, tables) is
    still a register array. Banking it is the next P2 step.
- **P3, telemetry.** Twelve 64-bit counters with snapshot export
  (`TELEMETRY.md`), reconciled with the testbench bus monitors.

There is still no vendor synthesis, timing, F2 shell integration or board
measurement, and Qwen-class shapes are not supported. Evidence:
`evidence/stream-20261130/`.

## Previous entries

## Scale-preserving acceptance passed — 2026-11-30

The scaled Q16 integer decoder passes a frozen, freshly authored Stories260K corpus of 2,799 teacher-forced targets. Next-token agreement is 97.25% and NLL degradation is 0.118%. Its floating reference matches pinned upstream llama2.c at all positions. The corpus contains no reused protected held-out or LFM ten-run evidence. Full results and checksums are in `evidence/scaled-acceptance/results.json`.

A five-layer compiler generated RTL tape passes 11 positions (three prompt plus eight generated) and 122,760 checks for intermediate values, logits, IDs and KV cache under changing configurations and variable AXI pressure. An independent pressure/seed run passed the same fixture. The user runnable `python -m tools.run_scaled_checkpoint` reads generated IDs from RTL simulation memory and was checked with text and ID prompts.

Corrected path cycle and traffic study covers 1/2/4/8 columns, nominal and congested memory. It records no prefetch overlap and no physical clock. F2 shell/host transport, memory mapping, timing closure, device resource use, power and physical tokens/s remain unverified. See `FULL_CORRECTION_PLAN.md`, `SCALED_INTEGER_CONTRACT.md`, and `F2_DEPLOYMENT_REQUIREMENTS.md`.


Updated 2026-11-29. The integration branch starts at PR #13 head
`0b8fab558e59460b674a337f8c72d2690321cc2c`. V1 archival evidence remains
frozen at tag `v1-four-personality-baseline`.

- The AXI target runs a compiler-generated two-layer INT8 GQA program
  from prompt IDs and parameter images to logits and greedy token feedback.
  All four prefill and four decode positions pass bit-exact differential
  checks. The stress run also checks a configuration change between
  positions and verifies both layers' final KV contents.
- The target supports independent 1/2/4/8-column GEMV, 16 physical lanes,
  and a batched GEMM command that reuses resident weights. The decoder
  prompt schedule still processes one causal position at a time.
- Measured weight residency and prefetch improve synthetic RTL inference
  latency. A same-clock full decoder experiment found equal execution
  cycles for the held-out fixed eight-column and tiny SSM policies.
- The scale-preserving compiler supports batch-one Llama with head dimension
  4 or 8 on the tested dense architecture. `python -m tools.run_scaled_checkpoint`
  executes text or token-ID prompts through the RTL simulator and reads the
  generated IDs back from external memory. F2 board integration and physical
  timing/resource closure remain open.

See [the implementation contract](RTL_INTEGRATION_GAPS.md),
[measured experiments](PERFORMANCE_EXPERIMENTS.md), and
[hardware readiness](HARDWARE_READINESS.md).

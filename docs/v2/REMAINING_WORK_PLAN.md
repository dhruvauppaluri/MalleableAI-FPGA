# MalleableAI-FPGA V2: remaining work

**Everything left between where V2 stands on 2026-12-16 and a multi-family accelerator measured on AWS F2: what each task is, when it counts as done, what it depends on, and what needs the owner.**

Status: plan, 2026-12-16. Written against branch `claude/sequence-state-engine-plan` at 5f4845d ([PR #22](https://github.com/dhruvauppaluri/MalleableAI-FPGA/pull/22), CI passing, not merged). It continues [the sequence state engine plan](SEQUENCE_STATE_ENGINE_PLAN.md) and replaces the open items in [NEXT_STEPS.md](NEXT_STEPS.md) and [KNOWN_ISSUES.md](KNOWN_ISSUES.md), both of which predate PR #22. Sizes are rough engineering effort (S: under a day, M: a few days, L: a week or more), not calendar dates.

## Bottom line

- **One path decides the schedule: Qwen3-0.6B at real size.** It needs four compiler or RTL pieces, then a quality gate on a fresh split, then a reduced-layer RTL check against the real weights:
  - attention width decoupled from model width (Qwen3-0.6B projects 1,024 to 2,048)
  - half-split RoPE
  - vocabulary tiling
  - one KV read per GQA group
  
  Everything numeric after that (ablations, longer contexts) builds on it.
- **Physical timing hasn't been checked since 2026-12-03.** The last Vivado run was before M3b and before the sequence engine and lanes existed, and it estimated about 64 MHz. A Vivado run on a build host comes first, because every bandwidth figure in the plan assumes 250 MHz.
- **Two findings change the plan:**
  - **`SEQ_ATTEND` streams KV once per query head, not once per GQA group.** For Qwen3-0.6B (16 query heads, 8 KV heads) that doubles KV traffic, from the plan's 0.94 GB to 1.88 GB per token at 4K. Reading once per group is now a P3 task.
  - **Half-split RoPE needs no RTL change.** Permute the rows of each head's `q_proj` and `k_proj`, and the `q_norm`/`k_norm` weights, offline. Q·K, RMSNorm and the RoPE arithmetic are unchanged by the permutation, so the existing adjacent-pair RTL is exact.
- **Three things need the owner:**
  - **Approval for paid AWS actions:** the F2 HBM benchmark, the F2 accelerator build, and any F2-hosted Vivado run.
  - **The checkpoints:** they and their frozen data are on the Zephyrus/WSL machine, not this Mac.
  - **Decisions,** listed in [Decisions](#decisions-the-owner-needs-to-make).
- **Families after Qwen3-0.6B likely need head_dim 256.** By their public configs, Gemma 3 (the sliding-window candidate) and Qwen3.5's attention layers use 256; confirm each `config.json` before starting. The SEQ geometry field holds head_dim in 8 bits today, so it would have to be widened.

<!--FIG:path-->

## Where things stand (2026-12-16)

| Area | Done | Evidence |
|---|---|---|
| Sequence state engine | `SEQ_CFG`/`SEQ_APPEND`/`SEQ_ATTEND`; FULL, WINDOW (ring sized for batched prefill), STATE slots with commit/rollback at the engine ports; KV out of scratch | `make test-seq-state test-v2-seq` |
| Memory lanes | 1–32 striped lanes, per-lane fabric with critical-first arbitration, 512-bit AXI4 → 256-bit AXI3 adapter, standalone HBM benchmark in simulation | `make test-v2-hbm` |
| Model shapes | head_dim 4–128, Qwen3 QK-norm, per-layer sliding windows | `make test-v2-wide-heads` |
| Telemetry | Counters 12–14 (`seq_read_beats`, `seq_write_beats`, `seq_starved_cycles`) | `docs/v2/TELEMETRY.md` |
| Regression | `make test-rtl` 126 PASS lines, bit-exact; host suite green on CI | PR #22 checks |
| Synthesis | Yosys structural, no latches in new modules; Verilator lint clean | `make synth-v2-axi` |

Not anywhere yet: a Vivado run of the current top, a real Qwen-class checkpoint through V2, any F2 measurement, the convolution or recurrent engines, MoE.

## Rules for every task

- ADR-0012 is the contract. Any change to arithmetic needs an ADR or a contract entry before code depends on it.
- `make test-rtl` stays bit-exact at every step. Lane counts 1, 2, 4, 8 and 32 must agree.
- Quality gates use fresh, never-used splits. Consumed held-out data, including V1's Qwen3, Qwen3.5 and LFM held-out data and LFM's ten benchmark runs, is never rerun. Qwen-class gates are at least 90% next-token agreement and at most 5% NLL degradation.
- Simulated cycles are never reported as tokens/s. Performance comes from hardware counters, and board figures come from F2 only.
- Every paid AWS action needs the owner's explicit approval, one action at a time.

## Order of work

| Milestone | Contents | Gate |
|---|---|---|
| M0 | PR #22 merged; Vivado re-run of the current top | Timing report recorded with its critical paths |
| M1 | Qwen3-0.6B pieces: attention width, RoPE permutation, vocabulary tiling, GQA-group reads, tied head | Synthetic fixtures at Qwen3-0.6B shape (reduced layers) bit-exact |
| M2 | Qwen3-0.6B Q16 baseline | Fresh-split gate passes; reduced-layer RTL bit-exact on the real weights |
| M3 | HBM benchmark on F2 (paid) | Measured bandwidth and latency per lane configuration |
| M4 | Timing near 250 MHz | Vivado post-route slack within target, or a recorded achieved clock |
| M5 | ADR-0013 ablations | Every run recorded; a combination adopted or Q16 kept |
| M6 | Sliding-window family (Gemma 3 1B) | Fresh-split gate; RTL fixtures |
| M7 | LFM2 | ADR-0015 convolution part accepted; gate; RTL fixtures |
| M8 | Qwen3.5 | ADR-0015 DeltaNet part accepted; gate; RTL fixtures |
| M9 | Accelerator on F2 (paid) | First measured clock and tokens/s for Stories260K, then Qwen3-0.6B |
| M10 | MoE | Router and indirect weight stream; gate on an MoE model |

M3 can run any time after the owner approves it, because the benchmark doesn't depend on the accelerator. M5 can overlap M6 and M7: they touch different code.

## 0. Land PR #22

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 0.1 | Owner review and merge of PR #22 | Merged to `main` | S | Owner |
| 0.2 | Refresh the plan page with the head_dim and QK-norm work and this plan | Page republished | S | — |

## 1. Physical design

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 1.1 | Vivado out-of-context synthesis of the current `v2_axi_top` (M3b scratch, engine, lane fabric) at the decoder's real `LOCAL_WORDS`, with `docs/v2/evidence/f2-ooc/synth.tcl` | Slack, logic levels, LUT/BRAM/URAM/DSP per module recorded under `docs/v2/evidence/` | M | A Linux host with Vivado; an F2 dev instance is paid and needs approval |
| 1.2 | Pipeline the paths 1.1 reports. Expected candidates after M3b: RoPE multiply and round after the read register, attention score scaling, `invalid` fan-in to the scratch write port, the lane fabric's grant logic at 32 lanes | Each path fixed bit-exact; re-run shows the next limit | M–L | 1.1 |
| 1.3 | Move the exp table and the score buffer to block or UltraRAM with registered reads | Bit-exact; Vivado confirms the mapping | M | 1.1 |
| 1.4 | Place and route in the F2 shell, with lanes, fabric and engine floorplanned into SLR0 and every SLR crossing registered | Post-route timing report | L | 1.2, 9.4 |
| 1.5 | Extend `make formal-v2-dma` to `hbm_lane_fabric`, `hbm_striped_reader` and `axi_lane_adapter` (no lost or reordered beats, `RREADY` never drops, 4 KB-safe bursts) | Bounded proofs pass | M | Yosys 0.34+ with SymbiYosys |
| 1.6 | Clock-domain crossing for 450 MHz HBM ports (AWS clock converter) and its CDC checks | CDC report clean | M | 9.4 |

## 2. Qwen3-0.6B Q16 baseline (rest of P3)

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 2.1 | **Attention width ≠ model width.** `validate_model` requires `n_heads × head_dim = d_model`; Qwen3-0.6B has 16 × 128 = 2,048 against d_model 1,024. Size Q, attention output and `o_proj` from `n_heads × head_dim` in the reference, compiler and fixtures | Synthetic decoder at 1,024/2,048 bit-exact | M | — |
| 2.2 | **Half-split RoPE by offline permutation.** In each head, reorder `q_proj`/`k_proj` rows (and `q_norm`/`k_norm` weights) from half-split to adjacent-pair order. No RTL or contract change | Permuted and unpermuted float models give identical logits; scaled reference agrees with the RTL | S | — |
| 2.3 | **Vocabulary tiling.** Stream `lm_head` in tiles that fit scratch, store each tile's logits to external memory, and keep a running (max, index) across tiles in `ARGMAX`. Covers Qwen3's 151,936 rows and Gemma 3's 262,144 | Tiled argmax equals the untiled one on synthetic vocabularies above 65,535; every logit observable | M | Small RTL change to `ARGMAX` |
| 2.4 | **One KV read per GQA group.** Today each query head issues its own `SEQ_ATTEND`. Let the attention unit score all G query heads of a group from one K beat, with G score buffers and G value accumulators | Bit-exact; `seq_read_beats` per token falls by G (2 for Qwen3-0.6B) | L | RTL; area of G score buffers is checked in 1.1 |
| 2.5 | **Tied output head.** Confirm the scaled export uses the embedding table as `lm_head` (one copy in HBM, read by both gather and the head stream) | Export test with `tie_word_embeddings` | S | — |
| 2.6 | **Scratch and buffer sizing at real shape.** Size `LOCAL_WORDS` for d_model 1,024, d_ff 3,072 and a 4-token prefill batch; `SCORE_WORDS` 4,096 for the first gate; `SEQ_LAYERS` 28 | Codegen accepts the full model; Vivado (1.1) re-run at that size | S | 2.1 |
| 2.7 | **Fresh-split quality gate.** Pick a never-used split, freeze it with hashes, and run the scaled host reference of Qwen3-0.6B against the float model | ≥ 90% agreement, ≤ 5% NLL degradation, record with checkpoint, split and source hashes | M | Zephyrus checkpoints (owner) |
| 2.8 | **Reduced-layer RTL on real weights.** Two layers of the real checkpoint plus the full head, a few tokens, under Verilator | Every intermediate, KV word and token bit-exact | M | 2.1–2.6, checkpoints |
| 2.9 | **Full 28-layer RTL run** for a short prompt (long simulation, run in the background) | Bit-exact tokens | M | 2.8 |

If 2.7 fails, diagnose before changing numerics: localize the first layer and site that diverges (as V1 did for Qwen3.5), then decide with the owner. Calibration and per-layer fallbacks come before any format change.

## 3. Sequence state engine: rest of ADR-0014

The engine stores each layer's history in one contiguous region with a capacity. That's enough for one sequence at the 4,096 gate. Multiple sequences, prefix sharing and contexts past HBM need the rest of the plan's commands.

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 3.1 | Block tables: `BLOCK_TOKENS` blocks, on-chip table per sequence, free-block FIFO kept full by the host | Randomized append/read against a Python model across block boundaries | L | — |
| 3.2 | `SEQ_OPEN` / `SEQ_CLOSE` and multiple sequences | Two interleaved sequences bit-exact | M | 3.1 |
| 3.3 | Tail buffer (newest 8 positions on chip), `SEQ_COMMIT` / `SEQ_ROLLBACK` as commands for FULL and WINDOW; wire the STATE commit/rollback ports to these commands | Rollback restores the exact prior stream | M | 3.1 |
| 3.4 | `SEQ_PREFETCH` at prefetch priority; prefetch the next layer's first blocks during the MLP | Bit-exact; `seq_starved_cycles` falls | M | — |
| 3.5 | `SEQ_COPY` for prefix sharing and STATE snapshots | Shared prefix read by two sequences | M | 3.1 |
| 3.6 | `SEQ_SPILL` / `SEQ_RESTORE` to DDR4 | Spilled and restored sequence bit-exact | L | 3.1, DDR4 in the memory model |
| 3.7 | Lane counters `lane_busy_cycles[i]` and `lane_critical_wait_cycles` | Counters reconcile with a bus monitor in simulation | S | — |
| 3.8 | Widen the SEQ geometry field so head_dim can be 256 (8 bits today) | Directed tests at 256 | S | 5.1 |

## 4. Throughput (from NEXT_STEPS)

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 4.1 | Exact reciprocal division (multiply by a precomputed reciprocal, one-step remainder correction) for packing, RMS scaling, SwiGLU and attention output; then widen those stages and RoPE to `VECTOR_LANES` | Bit-exact; cycles fall at equal lanes | L | — |
| 4.2 | Wider compute side, so lanes pay off. The lane study showed one lane already feeds today's 32-byte consumers | `STREAM_BYTES` 64/128 bit-exact; Vivado area recorded | L | 1.1 |
| 4.3 | On-device command ring: fetch commands from HBM, signal the host once per token. Today the host handshakes every command | `host_wait_cycles` near zero in simulation | L | — |
| 4.4 | Set `STREAM_OUTSTANDING`, `LANE_MAX_BURST` and `LANE_STRIPE` from the F2 benchmark | Parameters changed with the measurement cited | S | 9.2 |

## 5. Numerics experiments (ADR-0013)

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 5.1 | head_dim 256: score scale entry (round(2^30/16) = 67,108,864), accumulator bounds restated, fixtures | Bit-exact sweeps at 256 | M | — |
| 5.2 | Write A4's integer rescaling and rounding rule into ADR-0013 before any run, and drop the `seq_k_repeat_beats` counter it still names (K is read once) | ADR updated | S | — |
| 5.3 | A1 (K16 block-scaled), A2 (V8), A3 (INT16 queries), A4 (online softmax), each alone in the host reference on one fresh split | Four records, pass or fail, with hashes | M | 2.7 |
| 5.4 | C1 (passing factors combined) and C2 (per-layer Q16 fallback chosen on a calibration split, confirmed on a separate validation split) | Records; decision | M | 5.3 |
| 5.5 | RTL for the adopted formats only: per-layer format field in the engine, scale application after the dot product, bound proofs | Bit-exact for each format; a production ADR accepts it | L | 5.4 |

## 6. Sliding-window family (P5 on a real model)

Gemma 3 1B is the candidate: it has local and global layers, needs head_dim 256 and has a 262,144-row vocabulary. Confirm its `config.json` before starting.

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 6.1 | Per-layer RoPE tables (local and global layers use different bases) | Fixture with two tables | M | — |
| 6.2 | Offline folds: (1 + w) RMSNorm gain, embedding scale | Float equivalence test | S | — |
| 6.3 | GeGLU with a tanh-approximate GELU in Q16: an integer contract entry, then RTL | Contract entry, bit-exact sweeps | M | Contract change |
| 6.4 | Fresh-split gate, then reduced-layer RTL | Gate passes; bit-exact | M | 2.3, 3.8, 5.1 |

## 7. LFM2 (P6)

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 7.1 | Emulate ADR-0015's convolution contract (Q16 inputs and slots, Q30 taps) against FP32 on a fresh split; accept the convolution part of ADR-0015 | Gate passes in emulation; ADR accepted | M | LFM2 checkpoint |
| 7.2 | Convolution vector subtype reading its slot from the engine and writing it back through `state_in`; connect the STATE ports at the top | Bit-exact with the reference over many tokens, including rollback | L | 7.1 |
| 7.3 | LFM2's gated short-conv block (input projections and gates) through the existing scaled operations | Reduced-layer RTL bit-exact | M | 7.2 |
| 7.4 | Fresh-split gate on the whole model. LFM's V1 held-out data and its ten benchmark runs stay untouched | Gate passes | M | 7.3 |

## 8. Qwen3.5 (P7)

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 8.1 | Emulate DeltaNet candidates A (Q16 state, Q30 decay) and B (Q30 state in 64 bits) on a fresh split; choose one; accept the DeltaNet part of ADR-0015 | Records for both; ADR accepted | M | Qwen3.5 checkpoint |
| 8.2 | Recurrent engine over the streamed state (large slots: one d_k × d_v matrix per head) | Bit-exact over many tokens | L | 8.1 |
| 8.3 | Gated attention output, partial rotary (64 rotary dimensions per the V1 diagnostics), Qwen3.5's attention head_dim (256 if its `config.json` confirms), the short convolution inside DeltaNet layers | Each bit-exact; `validate_model` stops rejecting `partial_rotary_factor` | M | 5.1, 7.2 |
| 8.4 | Fresh-split gate, reduced-layer RTL | Gate passes; bit-exact | M | 8.2, 8.3 |

## 9. F2 bring-up (P8, every step paid, approval each time)

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 9.1 | Wrap `hbm_bench` in the F2 shell: OCL registers, 32 pseudo-channels; a second build with the 512-bit adapter | Two AFIs | L | Approval; AWS account |
| 9.2 | Run the matrix in `HBM_BENCHMARK.md` (modes, patterns, bursts, outstanding 1–32, 1/8/16/32 lanes) for both configurations | Measured GB/s and latency recorded apart from simulation evidence; 370 GB/s replaced by the measured figure | M | 9.1, approval |
| 9.3 | Host transport: load, execute, poll and collect, with the simulator implementation kept for contract tests | Same command stream runs on the simulator and the board | L | — (simulator side), approval (board side) |
| 9.4 | Accelerator in the shell: clocks, resets, constraints, lane ports to pseudo-channels, OCL command path | AFI built; post-route timing | L | 1.2, 9.3, approval |
| 9.5 | First board runs: Stories260K, then Qwen3-0.6B at 4,096, with counters and measured clock | Measured tokens/s with checkpoint, AFI and source hashes | M | 9.4, 2.9, approval |

## 10. MoE (P9)

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 10.1 | ADR for routing numerics (integer softmax or top-k on logits, tie-breaking) | Accepted | M | — |
| 10.2 | Assign the reserved fields: indirect bit in `STREAM_GEMV_Q16`, routing registers, expert table region, expert counters | Directed tests; unset fields still fail closed | M | 10.1 |
| 10.3 | Router subtype and indirect weight stream (experts selected per token) | Bit-exact | L | 10.2 |
| 10.4 | OLMoE-1B-7B or Qwen1.5-MoE-A2.7B: fresh-split gate, reduced-layer RTL | Gate passes; bit-exact | L | 10.3 |

## 11. Longer contexts

| ID | Task | Done when | Size | Needs |
|---|---|---|---|---|
| 11.1 | Restate the probability-sum and value-sum bounds for `POS_BITS` and head_dim 128/256 in ADR-0014 | Proof written | S | — |
| 11.2 | Gates at 8K, 16K and 32K: runtime values only (`SCORE_WORDS` and validation limit), plus attention tests at each boundary | Bit-exact at each gate | M | 1.3 |
| 11.3 | 64K and 128K: either online softmax (A4) to remove the score buffer, plus K16/V8 or DDR4 tiering (3.6) for capacity | Decision from 5.4 and 9.2 | L | 5.4, 3.6 |

## 12. Later (V2 options and V3)

- INT4 weights in `stream_gemv`, unpacked before the MACs, with a fresh-split gate.
- Speculative decoding: needs one STATE snapshot per drafted token (`SEQ_COPY`).
- Learned scheduling from counter traces (only after real trade-offs exist).
- Dense 1–8B models (Llama 3.2/3.1, Qwen2.5, Phi-3) reuse 2.x and 6.x.
- V3: separate prefill silicon, chunked recurrent prefill.

## 13. Housekeeping

| ID | Task | Size |
|---|---|---|
| 13.1 | Rewrite `KNOWN_ISSUES.md` and `NEXT_STEPS.md` (both still say head_dim 4 or 8 and predate the engine) | S |
| 13.2 | Retire orphan modules (`kv_cache.sv` aliases slots above 16; `pingpong_scratchpad`, `perf_counters`, `scheduler_lut`, `int4_unpack`, `block_scale_acc`, `int8_rmsnorm`) or mark them regression-only | S |
| 13.3 | Install the host test dependencies (`torch`, `tokenizers`, `httpx2`) in this Mac's `.venv` so the full host suite runs locally, as it does on CI | S |
| 13.4 | Store or drop `exec_mode` and `tile` in `CONFIG_UPDATE` (validated but unused) | S |

## Decisions the owner needs to make

| Decision | Options | When |
|---|---|---|
| Where Vivado runs | Your Linux machine with Vivado (free) or an F2 dev instance (paid) | Now, for 1.1 |
| F2 HBM benchmark | Approve the AFI builds and the run matrix, one action at a time | Any time; doesn't block M1–M2 |
| Where the checkpoint gates run | Zephyrus/WSL, where the checkpoints and frozen splits are, or copy them to this Mac (no downloads without the opt-in tool) | Before 2.7 |
| Sliding-window model | Gemma 3 1B (head_dim 256, new GeGLU and norm folds) or a later 7B model with head_dim 128 | Before 6.x |
| DeltaNet state format | Candidate A or B, after 8.1's emulation | After 8.1 |
| Adopting ADR-0013 formats | Accept, reject or keep Q16 per layer, after 5.4 | After 5.4 |

## Risks

| Risk | Effect | Response |
|---|---|---|
| Qwen3-0.6B fails its gate under Q16 | M2 and everything after it waits | Localize first; calibration and per-layer choices before format changes; owner decides |
| Timing stays well below 250 MHz after 1.2 | All bandwidth ceilings scale down | Report the achieved clock; widen the datapath (4.2) rather than chase frequency |
| G score buffers for GQA reads cost too much area at 4K+ | 2.4 limited | Online softmax (A4) removes them; or group only the K pass |
| HBM efficiency far below 80% on F2 | 370 GB/s unreachable | Plans already use 256 GB/s as the conservative point |
| Full 28-layer RTL simulation is slow | 2.9 takes hours | Run it once in the background; reduced-layer runs carry routine checks |
| ADR-0015's integer DeltaNet state fails quality | Qwen3.5 blocked | Candidate B (wider state) or keep Qwen3.5 out of V2 |

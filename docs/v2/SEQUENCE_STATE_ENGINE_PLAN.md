# Sequence state engine and memory subsystem plan

**Splitting V2's Scratch + AXI into a sequence state engine and a parameterized HBM memory subsystem, so V2 can run conventional Transformers, sliding-window attention, convolutional mixers and recurrent-state models on AWS EC2 F2 (VU47P + HBM).**

Status: plan, 2026-12-15. Written against `main` at 7f53844. Interface changes are proposed in [ADR-0014](../adr/0014-sequence-state-engine-and-memory-lanes.md); the experimental KV formats are in [ADR-0013](../adr/0013-experimental-kv-precision-ablations.md). Nothing here is implemented or measured yet.

## Bottom line

- **KV travels the narrowest path in V2 today.** `compile_scaled_decoder` stores each new key and value with `DMA_STORE`, then reloads the whole history of every KV head into scratch with `DMA_LOAD`. Both use 4-byte Q16 words on the 32-bit `m_axi` port, which has 32-bit addresses. This is bit-exact for Stories260K (head_dim 8), but it blocks the next family:
  - **Capacity.** With the 12,288-word scratch Vivado was run at, one Qwen3-0.6B head (head_dim 128) holds about 48 positions of K and V history.
  - **Bandwidth.** At the 250 MHz target clock the 32-bit port moves at most 1 GB/s. At 4K context, Qwen3-0.6B's Q16 KV is 0.94 GB per token, so the port alone caps decode near 1 token/s. This is port-width arithmetic, not a measurement.
- **The split:**
  - A **sequence state engine** (`rtl/memory/seq_state_engine.sv`) manages all per-sequence state in three modes: `FULL` (growing KV), `WINDOW` (sliding-window ring) and `STATE` (fixed-size convolution or recurrent state). It stores, addresses, pages and streams that state. It does no arithmetic: attention, convolution and recurrence stay in their own compute engines.
  - A **memory subsystem** with a parameterized number of HBM lanes, each either a native 256-bit AXI3 port or a 512-bit AXI4 port with width, clock and protocol conversion. Each lane has its own arbiter. The 32-bit `m_axi` port keeps descriptors, gathers and outputs.
- **Numerics, in order:**
  1. A correct Qwen3-0.6B baseline under the existing ADR-0012 Q16 semantics.
  2. Then ADR-0013 ablations, each factor alone first: K16, V8, INT16 queries and online softmax.
  3. Then the combination of the factors that pass, with per-layer Q16 fallback and fresh validation splits.
- **Context:** 4,096 positions is the first verification gate. Addresses, positions, block tables, counters, command fields and attention bounds are parameterized for at least 32K, with a path to 128K.
- **Family order:** Stories260K → Qwen3-0.6B → sliding-window attention → LFM2 (convolution) → Qwen3.5 (gated DeltaNet recurrence) → MoE. MoE interfaces are reserved now and fail closed until implemented.
- **Bandwidth:** 256-bit lanes at 250 MHz give at most 256 GB/s; 512-bit lanes are capped by the HBM ports at about 461 GB/s raw. **370 GB/s is a stretch target**, not a measured result. A standalone HBM benchmark measures the real figure independently of the accelerator.
- **Prefill and decode stay on one architecture for V2.** Separate prefill hardware is reserved for V3.

<!--FIG:split-->

## Implementation status (2026-12-15)

What is left, task by task: [REMAINING_WORK_PLAN.md](REMAINING_WORK_PLAN.md).

Everything below was verified in RTL simulation, bit-exact against the ADR-0012 reference, on branch `claude/sequence-state-engine-plan`. None of it has run on F2. Cycle figures are simulator cycles, not board rates.

| Phase | State | Evidence |
|---|---|---|
| P0 Prepare | Partly done: address and position parameters (`ADDR_BITS` 34, `POS_BITS` 24, `SCORE_WORDS`), counters 12–14, N-lane AXI3/AXI4 memory model, standalone HBM benchmark in simulation. Not done: Vivado re-run after M3b (Vivado is not available on this machine; it needs an F2 or Linux build host) | `make test-v2-hbm`, `docs/v2/HBM_BENCHMARK.md` |
| P1 Engine, FULL mode | Done: `seq_state_engine.sv`, `SEQ_CFG`/`SEQ_APPEND`/`SEQ_ATTEND`, stream-fed attention; history no longer staged in scratch | `make test-seq-state test-v2-seq`; decode at 48 positions 7,058 → 4,266 cycles per token nominal, 13,896 → 4,743 congested; narrow reads 12,704 → 416 bytes per token (`docs/v2/evidence/seq-engine-20261215/`) |
| P2 Memory lanes | Done: `hbm_striped_reader`, `hbm_lane_fabric`, `axi_lane_adapter` (512-bit AXI4 to 256-bit AXI3); 1–32 lanes bit-identical | `make test-v2-hbm`; slower-than-consumer lanes: 2–4 lanes cut decode cycles 14–22% |
| P3 Qwen3-0.6B baseline | Started: head_dim 16–128 (Qwen3's 128 included) in the RTL, reference and compiler, and QK-norm (per-head RMSNorm before RoPE, run as the existing scaled RMSNorm per head), bit-exact on decoders and extreme-value sweeps. Not done: half-split RoPE, vocabulary tiling past 65,535 rows, the real checkpoint and its fresh-split gate | `make test-v2-wide-heads` |
| P4 ADR-0013 ablations | Not started; waits for P3 | — |
| P5 Sliding window | Done ahead of P3 on the synthetic model: per-layer `layer_types`/`sliding_window`, WINDOW rings sized for batched prefill, local/global decoders | `make test-v2-seq` |
| P6/P7 LFM2, Qwen3.5 | Engine side done (STATE slots with commit/rollback); compute engines wait for ADR-0015 | `make test-seq-state` |
| P8 F2 | Not started (needs approval for each paid action) | — |
| P9 MoE | Not started. The SEQ commands' unused bits fail closed; the MoE fields of section 9 (indirect weight stream, routing registers, expert table) are not assigned in RTL yet | — |

## 1. Decisions this plan follows

| # | Decision (2026-12-15) | Where it lands |
|---|---|---|
| 1 | LFM2 and Qwen3.5 before MoE; MoE interfaces reserved now | Sections 10 and 15 |
| 2 | 32 native 256-bit AXI3 HBM channels at up to 450 MHz; support 256- and 512-bit compute-side lanes; 370 GB/s is a stretch target; independent bandwidth benchmarks; account for two-pass attention (it reads K once: scores stay on chip) | Sections 3, 7 and 14 |
| 3 | Qwen3-0.6B Q16 baseline first; ablate K16, V8, INT16 queries and online softmax independently; per-layer Q16 fallback; fresh splits | Section 11, ADR-0013 |
| 4 | 4,096 positions as the first gate; design for 32K or more, path to 128K; parameterize every bound | Section 6.6 |
| 5 | Sequence state engine with FULL, WINDOW and STATE; compute stays in its engines | Section 6, ADR-0014 |
| 6 | Prefill and decode unified in V2; separate prefill silicon is V3 | Section 12 |
| 7 | Bit-exact verification, evidence provenance, physical timing validation, approval for paid AWS actions | Sections 14 and 16 |

## 2. What V2 is today

| Area | Current state | Source |
|---|---|---|
| Execution contract | ADR-0012: per-row INT8 weights with Q30 row scales, dynamic INT8 activations, Q16 vectors, INT32 dot products, Q30 exponential table | `SCALED_INTEGER_CONTRACT.md` |
| Top level | `v2_axi_top`: 128-bit commands, a host handshake per command, tagged completions, fail-closed | `rtl/controller/v2_axi_top.sv` |
| Weight path | `w_axi`, 256-bit, AXI4 bursts, up to 4 in flight, into `stream_gemv`; row scales in the stream (`STREAM_GEMV_Q16`) | `rtl/memory/axi_stream_reader.sv` |
| Narrow path | `m_axi`, 32-bit data and 32-bit addresses: descriptors, activations, KV, gathers | `rtl/memory/axi_word_dma.sv` |
| KV | One external region per layer: [K or V][KV head][position][component], Q16. Each token: store new K/V, reload the head's history into scratch, attend from scratch; one history load per GQA group | `compiler/scaled_decoder.py` |
| Attention | `scaled_attention`: head_dim 4 or 8, at most 4,096 positions, two passes, about 2·head_dim/lanes cycles per key per head per pass | `NEXT_STEPS.md` |
| Scratch | 8 banks of block RAM with registered reads; Vivado run at `LOCAL_WORDS=12288` | `PROJECT_STATE.md` |
| Timing | About 64 MHz estimated after M1–M3; target 250 MHz; M3b awaits a Vivado re-run | `NEXT_STEPS.md` |
| Unused | `rtl/memory/kv_cache.sv` (16 on-chip entries, not instantiated by `v2_axi_top`) | |

## 3. Decode budget

At batch 1 each token reads every active weight once and the live sequence state once. The attention unit computes softmax in two passes, but pass 1 keeps every normalised score in an on-chip buffer (`SCORE_WORDS` entries of 72 bits), so pass 2 reads only V: K and V are each read once. Implementation showed this; the first version of this plan wrongly assumed K was read twice. The two-pass cost is therefore the score buffer, which grows with context (36 KB at 4K, 288 KB at 32K and 1.15 MB at 128K per attending head), not bandwidth. Qwen3-0.6B: 28 layers, 8 KV heads, head_dim 128, INT8 weights of about 0.60 GB including the tied output head. Ceilings are bandwidth arithmetic at two bandwidth points, not measurements.

<!--FIG:roofline-->

| KV variant (Qwen3-0.6B) | KV read per token at 4K | Total at 4K | Ceiling at 256 GB/s | Ceiling at 370 GB/s (stretch) | KV read per token at 32K | Ceiling at 32K, 370 GB/s |
|---|---|---|---|---|---|---|
| A. Q16, two-pass with on-chip scores (implemented) | 0.94 GB | 1.54 GB | about 166 | about 240 | 7.5 GB | about 46 |
| B. Q16, online softmax (ablation A4) | 0.94 GB | 1.54 GB | about 166 | about 240 | 7.5 GB | about 46 |
| C. K16, V Q16 (ablation A1) | 0.70 GB | 1.30 GB | about 196 | about 284 | 5.6 GB | about 59 |
| D. K16 + V8 (combination, if both pass) | 0.35 GB | 0.95 GB | about 269 | about 389 | 2.8 GB | about 108 |

What this shows:

- **At 4K, KV is already the larger cost for Qwen3-0.6B** (0.94 GB of KV against 0.60 GB of weights in the baseline), and it grows linearly with context.
- **Online softmax saves no bytes.** It removes the score buffer, which is what limits context length on chip: it is the path past 128K. K16 (A1) is the first bandwidth saving; K16 with V8 (D) is the largest.
- **Capacity per sequence:** Qwen3-0.6B at 32K needs 7.5 GB of Q16 KV, which fits in HBM. At 128K it needs 30 GB in Q16, which does not fit the 16 GiB of HBM, but 11.3 GB in K16/V8, which does. So the 128K path depends on ADR-0013 (or on DDR4 tiering).
- **Other families** (from public configs, INT8 weights, K16/V8, 4K, 370 GB/s): Llama 3.2 1B about 276 tokens/s, Gemma 2 2B about 126, Llama 3.1 8B about 44. Their Q16 ceilings are lower in proportion to their KV share.
- **STATE layers do not grow with context.** A recurrent layer reads and writes its whole state once per token, so its traffic is twice the state size per layer, at any context length. The compiler computes it from the model's config.

## 4. Architecture

<!--FIG:datapath-->

| Block | Owns | Replaces |
|---|---|---|
| **Sequence state engine** | Per-sequence storage in HBM (and DDR4 later); block tables; FULL, WINDOW and STATE modes; storage format; tail buffer; commit and rollback; streams to and from compute engines; its counters | `DMA_STORE` of new K/V, `DMA_LOAD` of history, history regions in scratch, unused `kv_cache.sv` |
| **Memory subsystem** | `HBM_LANES` lanes (256-bit AXI3 or 512-bit AXI4 with conversion); per-lane arbiters; striping; weight stream into `stream_gemv`; narrow `axi_word_dma`; scratch | The single `w_axi` port and the KV use of `m_axi` |
| **Attention unit** (from `scaled_attention`) | Q·K, softmax, P·V for a whole GQA group per key read | Reading history from scratch |
| **Convolution engine** (new vector subtype, LFM2) | Short causal convolution over the state ring | — |
| **Recurrent engine** (new, Qwen3.5) | Gated DeltaNet state update and readout | — |

The engine and the weight stream share every lane, so whichever stream compute is waiting on gets the full bandwidth. A fixed split of lanes would be right at only one context length.

## 5. Memory map

### Addresses

`v2_axi_top` uses 32-bit AXI addresses today (4 GiB). 16 GiB of HBM needs 34 bits, and HBM plus 64 GiB of DDR4 in one map needs 37. `ADDR_BITS` becomes a parameter, at least 34, on every AXI master and in every command field that carries an address.

### HBM (16 GiB, 32 pseudo-channels)

| Region | Contents | Layout |
|---|---|---|
| Weights | `STREAM_GEMV_Q16` images | Striped across lanes in 4 KB chunks, in stream order |
| Sequence state | FULL and WINDOW blocks; STATE slots | Blocks (section 6.2); sub-pages rotated across lanes |
| Tables | Exponential, RoPE, embedding, model descriptors, block tables in memory | Read per layer or per token |
| Reserved: expert table | MoE expert base addresses per layer | Reserved, unused until MoE |
| Command ring | Commands and token IDs | Host-visible (`NEXT_STEPS.md` item 5) |

Each lane uses only its own pseudo-channel, never the HBM switch to another channel.

### DDR4 (64 GiB)

Model library, sequence state spill, and the 128K tier if a model's KV exceeds HBM.

### On-chip

| Use | Size | Why |
|---|---|---|
| Stream FIFOs | about 0.5 MB | Keep compute engines fed through arbitration jitter |
| Tail buffer | about 2 MB | Newest tokens per active sequence |
| Block tables and sequence state registers | 128 KB at `BLOCK_ID_BITS=16` | Translation without memory reads |
| Weight FIFOs | about 2 MB | Lane skew in the weight stream |
| Small STATE slots (convolution rings) | per model | Optionally on chip; the engine decides by size |
| Scratch | activations only | KV history and staging leave scratch |

HBM is on SLR0, so lanes, arbiters, the state engine and the weight end of `stream_gemv` go in SLR0.

## 6. Sequence state engine

<!--FIG:kv-->

### 6.1 Modes

| Mode | Families | Storage | Per token |
|---|---|---|---|
| `FULL` | Llama, Qwen3, Qwen3.5 attention layers, LFM2 attention layers, global layers | Growing block list | Append one entry; stream all entries to the attention unit |
| `WINDOW(w)` | Sliding-window layers (Mistral v0.1, Gemma 2/3 local layers) | Ring of ceil(w/BLOCK_TOKENS)+1 blocks | Append; stream the last w entries |
| `STATE(bytes)` | LFM2 convolution, Qwen3.5 gated DeltaNet | One fixed slot per layer per sequence, double-buffered | Stream the slot to its engine; take the updated slot back into the shadow copy |

Each layer's descriptor selects its mode. A model can mix modes freely: Qwen3.5 mixes STATE and FULL layers, and Gemma mixes WINDOW and FULL.

### 6.2 Blocks and tables

- A block holds `BLOCK_TOKENS` positions (default 32) for every KV head of one layer. The same block id is used in every layer's region, so each sequence has one table per mode family (growing or ring).
- Each (head, K or V) inside a block is a sub-page. Sub-pages are spread across lanes and rotated by block id.
- Block tables live on chip. The host runtime owns allocation policy and keeps a free-block FIFO filled, so appends never wait on the host.

### 6.3 Engine ports

- **Read stream** per client (attention, convolution, recurrent): data, last and tag, with valid/ready.
- **Write stream** per client: appended entries (FULL, WINDOW) or the updated slot (STATE).
- Clients never see addresses. The engine translates (sequence, layer, head, position) to (lane, address).

### 6.4 Commit, rollback and the tail buffer

- FULL and WINDOW: the newest 8 positions stay on chip and merge with the HBM stream. `SEQ_COMMIT` and `SEQ_ROLLBACK` move only the length pointer.
- STATE: updates go to the shadow copy of the double-buffered slot. Commit makes it current; rollback discards it. That gives one step of rollback. Speculative decoding on STATE layers needs one snapshot per drafted token, so that is reserved for later.

### 6.5 Formats

- The format is a per-layer descriptor field. V2 starts with Q16 for FULL and WINDOW.
- ADR-0013 formats (K16, V8) are selectable per layer for experiments, and any layer can fall back to Q16.
- STATE formats need their own numeric ADR (section 11.3).

### 6.6 Context-length parameters

| Parameter | 4,096 gate | Built for | 128K path |
|---|---|---|---|
| `POS_BITS` (positions in commands, tables and counters) | 12 used | 17 (128K) | 17 |
| `BLOCK_TOKENS` | 32 | 32 | 32 or 64 |
| `BLOCK_ID_BITS` | 16 | 16 (65,536 blocks) | 16–18 |
| `ADDR_BITS` | 34 | 37 (HBM + DDR4) | 37 |
| Sum of Q30 probabilities | 43 bits (contract today) | 30 + `POS_BITS` + 1 = 48 | 48 |
| Probability-weighted value sums | 75 bits at head_dim ≤ 8 (contract today) | Re-derived for `POS_BITS` and `HEAD_DIM` in ADR-0014 | Same formula |
| Counters | 64-bit | 64-bit | 64-bit |

The first gate stays at 4,096 positions. Later gates (8K, 16K, 32K) only change runtime values, not RTL widths.

## 7. Memory subsystem

### 7.1 Lane configurations

| Configuration | Compute side | HBM side | Per lane | 32 lanes |
|---|---|---|---|---|
| `LANE_256_AXI3` | 256-bit AXI3, compute clock (250 MHz target) | Native 256-bit AXI3 port, clock-domain crossing to up to 450 MHz | 8 GB/s at 250 MHz | 256 GB/s |
| `LANE_512_AXI4` | 512-bit AXI4, compute clock | Width, clock and AXI4→AXI3 conversion (as in the AWS example) to a 256-bit port at up to 450 MHz | 16 GB/s on the compute side, capped at 14.4 GB/s by the port | about 461 GB/s raw |

370 GB/s is 80% of the 512-bit raw figure: a stretch target until the benchmark says otherwise.

### 7.2 Lane parameters

| Parameter | Values | Notes |
|---|---|---|
| `HBM_LANES` | 1–32 | 1 reproduces today's single port in simulation |
| `LANE_DATA_BITS` | 256, 512 | |
| `LANE_PROTOCOL` | `AXI3`, `AXI4` | AXI3 bursts are at most 16 beats and have no QoS signals; AXI4 bursts up to the 4 KB limit |
| `MAX_BURST_BEATS` | 16 (AXI3), up to 128 (AXI4, 256-bit) | Derived from protocol and width |
| `LANE_OUTSTANDING` | 4–32 | Short AXI3 bursts need more in flight to cover HBM latency |

Rules kept from `axi_stream_reader`: credit-based flow so `RREADY` never drops, 4 KB-safe bursts, fail closed on `SLVERR`/`DECERR`. Writes are never interleaved, even though AXI3 allows it.

### 7.3 Arbiters

One per lane, with three requesters: weight stream, sequence state engine, general DMA (prefill spills, model and state copies). Each request is tagged **critical** (a compute engine is blocked) or **prefetch**. Critical goes first; prefetch shares what is left. Writes are batched to limit turnarounds.

### 7.4 Counters

Implemented as counters 12–14, read by `COUNTER_SNAPSHOT` (`docs/v2/TELEMETRY.md`):

| Counter | Increments when |
|---|---|
| `seq_read_beats` (12), `seq_write_beats` (13) | A sequence-state beat moves (reads add every lane's beats of the cycle) |
| `seq_starved_cycles` (14) | The attention unit waits for a key or value beat |

Not yet implemented: `lane_busy_cycles[i]` and `lane_critical_wait_cycles`. A repeated-K counter is unnecessary, because K is read once.

## 8. One decode step

<!--FIG:timeline-->

Per attention layer: RMSNorm → Q/K/V projections → QK-norm and RoPE → `SEQ_APPEND` → attention (two passes over K in the baseline) → O projection → RMSNorm → MLP. For Qwen3-0.6B at 4K context in the baseline (Q16, two passes), attention is about 76% of a layer's bytes: 50 MB of K and V reads against 16 MB of weights. The weight stream prefetches the O projection and MLP during attention, and the state engine prefetches the next layer's first blocks during the MLP. A STATE layer replaces the attention phase with one slot read, the engine's update and one slot write.

## 9. Commands

New opcodes follow `STREAM_GEMV_Q16` (15), in the existing 128-bit format with tagged completions. Fields that carry positions use `POS_BITS`; fields that carry addresses use `ADDR_BITS` (wider addresses go through a descriptor in memory). Detailed in ADR-0014.

| Command | Fields | Effect |
|---|---|---|
| `SEQ_CFG` | layer, mode, window or slot bytes, heads, head_dim, format, client engine | Loads one layer's descriptor |
| `SEQ_OPEN` / `SEQ_CLOSE` | sequence, table pointer | Starts or frees a sequence |
| `SEQ_APPEND` | sequence, layer, scratch source, token count, speculative flag | FULL/WINDOW: writes new entries |
| `SEQ_READ` | sequence, layer, head, position range, client, pass | Streams entries or a slot to a client engine |
| `SEQ_WRITE` | sequence, layer, client | Takes an updated STATE slot back from a client |
| `SEQ_PREFETCH` | sequence, layer, range | Warms FIFOs at prefetch priority |
| `SEQ_COMMIT` / `SEQ_ROLLBACK` | sequence, token count | Accepts or discards speculative work |
| `SEQ_COPY` | source, destination | Prefix sharing; STATE snapshots |
| `SEQ_SPILL` / `SEQ_RESTORE` | sequence, range, DDR4 descriptor | Moves state between tiers |
| `STREAM_GEMV_Q16` (extended) | lane mask, priority; **reserved:** indirect (expert) addressing bit | Striped weight stream |

**Reserved for MoE, fail-closed until implemented:** the indirect-addressing bit in `STREAM_GEMV_Q16`, a routing register range written by a future router subtype, the expert-table memory region, the MoE values of the descriptor's MLP kind, and counter indices for expert traffic. A command that sets a reserved field returns a completion error.

## 10. Families

### 10.1 Model descriptor (per layer)

| Field | Values |
|---|---|
| Mixer | attention (FULL or WINDOW), short convolution, gated DeltaNet |
| Attention | q heads, KV heads, head_dim, window, Q/K/V bias, QK-norm, output gate, softcap |
| Position | RoPE table id (adjacent-pair today; half-split for Qwen3) |
| Norms | RMSNorm placement; (1 + w) gain |
| MLP | SwiGLU, GeGLU; **reserved:** MoE (experts, top-k, shared experts) |
| Numerics | Weight format; state format per mode |

### 10.2 Order

| Step | Family | What it proves | New pieces |
|---|---|---|---|
| 1 | Stories260K (works today) | Bit-exact path through the new engine | FULL mode |
| 2 | Qwen3-0.6B | A conventional Transformer at real size | head_dim 128, QK-norm, half-split RoPE, vocabulary tiling, paging, 4,096 gate |
| 3 | A sliding-window model (Gemma 3 1B or Gemma 2 2B, local and global layers) | Sliding-window attention | WINDOW mode, ring tables, softcap or QK-norm as the model needs |
| 4 | LFM2 (LFM2.5-230M, a V1 model) | Convolutional mixer beside attention | STATE mode with small slots, convolution engine, state numeric ADR |
| 5 | Qwen3.5 (Qwen3.5-0.8B, a V1 model) | Recurrent state beside attention | STATE mode with large slots, recurrent engine, gated attention output |
| 6 | MoE (OLMoE-1B-7B or Qwen1.5-MoE-A2.7B) | Sparse expert routing | Router, indirect weight stream (interfaces reserved now) |

Dense 1–8B models (Llama 3.2 and 3.1, Qwen2.5, Phi-3) reuse the pieces of steps 2 and 3 and can be added at any point after step 3.

## 11. Numerics

### 11.1 Baseline

ADR-0012 stays the contract. Qwen3-0.6B must first pass under the existing Q16 semantics, extended only where its shape requires: head_dim 128 (accumulator and bound proofs redone), QK-norm through the existing scaled RMSNorm, half-split RoPE (offline row permutation or a contract flag), vocabulary tiling. It is gated on a never-used validation split.

### 11.2 ADR-0013 ablations

Each factor is changed alone against the Q16 baseline, on the same fresh split, before any combination:

| Run | K | V | Queries for Q·K | Softmax |
|---|---|---|---|---|
| Baseline | Q16 | Q16 | Q16 | two-pass |
| A1 | **INT16 block-scaled** | Q16 | Q16 | two-pass |
| A2 | Q16 | **INT8 per token and head** | Q16 | two-pass |
| A3 | Q16 | Q16 | **INT16** | two-pass |
| A4 | Q16 | Q16 | Q16 | **online, single pass** |
| C1 | Factors that passed alone, combined | | | |
| C2 | C1 with per-layer Q16 fallback for the layers that fail | | | |

- Per-layer fallback choices are made on a calibration split and confirmed on a separate validation split, so the selection does not leak into the gate.
- Every run is recorded, pass or fail, with checkpoint, split and source hashes.
- The repo's existing gates apply (for Qwen-class models: at least 90% next-token agreement and at most 5% NLL degradation).
- Consumed held-out data is never used.

### 11.3 STATE numerics

V1 ran LFM2's convolution taps and ring, and Qwen3.5's DeltaNet state, in FP32 (`docs/qwen35-diagnostic-site-map.md`). V2 needs an integer contract for them (likely Q16 or Q30 state with explicit rounding and overflow checks). That needs its own ADR and fresh-split gate before steps 4 and 5.

## 12. Prefill and decode

- Both run on the same engines in V2. Prefill batches tokens so they share each weight pass (`STREAM_TOKENS`, 4 today, parameterized).
- `SEQ_APPEND` takes several positions at once. Attention within a prefill batch stays causal.
- STATE layers step through a prefill batch one token at a time, because the recurrence is sequential.
- Chunked recurrent prefill and separate prefill hardware are reserved for V3.

## 13. Compiler and runtime

1. `scaled_decoder.py`: replace store + history load + per-head `ATTENTION` with `SEQ_APPEND` + `SEQ_READ` into the attention unit; drop the history scratch regions.
2. Family plugins: read `config.json`, build from a shared op library, emit per-layer descriptors, reject unsupported shapes before export (`F2_DEPLOYMENT_REQUIREMENTS.md`).
3. Layout: stripe weights and state across lanes; size block pools from `HBM_LANES`, `BLOCK_TOKENS` and the requested context.
4. Host runtime: sequence manager, block allocator, prefix sharing, spill, counter reader.

## 14. Verification and evidence

- **Bit-exact gate:** `make test-rtl` passes unchanged at every step that does not change arithmetic, including every KV word comparison. Lane counts 1, 2, 4, 8 and 32 and both lane configurations must give identical results.
- **Memory model:** the AXI testbench gains N independent ports in AXI3 (16-beat) and AXI4 modes, each with its own latency and randomized backpressure.
- **Standalone HBM benchmark** (`rtl/memory/hbm_bench/`), independent of the accelerator:
  - A traffic generator per lane, configurable by burst length, outstanding depth, read/write mix, address pattern (sequential, lane-strided, random 4 KB pages) and active lane count.
  - Measures bytes, cycles and latency (minimum, mean, maximum) per lane and in aggregate.
  - Runs in simulation first. On F2, with your approval for each paid action, it runs in both `LANE_256_AXI3` and `LANE_512_AXI4`.
  - Evidence records the shell version, bitstream hash, clocks and parameters.
- **`seq_state_engine_tb`:** randomized appends, reads and slot writes against a Python model, including block boundaries, ring wrap, slot double-buffering, commit and rollback, and error injection.
- **Formal:** extend `make formal-v2-dma` to the lane arbiters and converters.
- **Physical:** every RTL step is followed by a Vivado run for the VU47P. Performance claims use counters and, on F2, measured clocks; simulated cycles are never reported as tokens/s.

## 15. Roadmap

<!--FIG:roadmap-->

| Phase | Scope | Done when |
|---|---|---|
| P0 Prepare | Vivado re-run after M3b; `ADDR_BITS` and `POS_BITS` parameters; new counters; N-port AXI3/AXI4 memory model; HBM benchmark in simulation | Timing recorded; counters reconcile with bus monitors; benchmark passes in simulation |
| P1 Engine, FULL mode | `seq_state_engine.sv`; `SEQ_APPEND` and `SEQ_READ`; attention reads the stream, two passes, whole GQA group per read; history leaves scratch | `make test-rtl` unchanged; Stories260K scratch words drop |
| P2 Memory lanes | `HBM_LANES` with both lane configurations; arbiters; striping | Bit-exact for every lane count and configuration; starvation counters fall as lanes are added |
| P3 Qwen3-0.6B baseline | head_dim 128, QK-norm, half-split RoPE, vocabulary tiling, block tables, 4,096 gate, Q16 semantics | Fresh-split gate passes; reduced-layer RTL bit-exact under Verilator |
| P4 ADR-0013 ablations | A1–A4 alone, then C1 and C2 | All runs recorded; a combination passes or the baseline stays |
| P5 Sliding window | WINDOW mode and ring tables on a Gemma-class model | Gate and RTL fixtures pass |
| P6 LFM2 | STATE mode with small slots; convolution engine; state numeric ADR | Gate and RTL fixtures pass |
| P7 Qwen3.5 | STATE mode with large slots; recurrent engine; gated attention output | Gate and RTL fixtures pass |
| P8 F2 bring-up (approval per paid action) | HBM benchmark on the board in both configurations, then the accelerator in the F2 shell | Measured bandwidth per configuration; first measured clock and tokens/s |
| P9 Later | MoE on the reserved interfaces; context gates at 8K, 16K and 32K; INT4 weights; speculative decoding; learned scheduling from the new counters | Each item has its own gate |

P8's benchmark half can start as soon as P0's benchmark exists, independent of the accelerator.

## 16. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Timing near 64 MHz until M3b is re-synthesized | Every bandwidth figure assumes 250 MHz | P0 closes it first; Vivado after every RTL phase |
| AXI3's 16-beat bursts need deep outstanding queues | 256-bit configuration below its ceiling | `LANE_OUTSTANDING` parameter; benchmark sweeps it |
| Real HBM efficiency below 80% | 370 GB/s unreachable | Treated as stretch; plans use 256 GB/s as the conservative point |
| The two-pass score buffer grows with context | `SCORE_WORDS` × 72 bits per attending head (1.15 MB at 128K) | Parameterised; ablation A4 (online softmax) removes it |
| Q16 KV does not fit 128K | 128K needs ADR-0013 formats or DDR4 | Parameters already allow it; gate later |
| STATE arithmetic has no integer contract yet | Blocks LFM2 and Qwen3.5 | Separate numeric ADR before P6 |
| SLR crossings near HBM | Timing | Lanes, arbiters and the engine in SLR0; register every crossing |

## Sources

- Repository: `README.md`, `AGENTS.md`, `docs/v2/PROJECT_STATE.md`, `docs/v2/NEXT_STEPS.md`, `docs/v2/SCALED_INTEGER_CONTRACT.md`, `docs/v2/MEMORY_BOTTLENECKS.md`, `docs/v2/TELEMETRY.md`, `docs/v2/F2_DEPLOYMENT_REQUIREMENTS.md`, `docs/adr/0006-diagnostic-key-cache-precision.md`, `docs/qwen3-precision-attribution-results.md`, `docs/qwen35-diagnostic-site-map.md`, `compiler/scaled_decoder.py`, `rtl/controller/v2_axi_top.sv`, `rtl/memory/kv_cache.sv`
- Owner decisions of 2026-12-15 (HBM channel description, priorities and gates)
- [Amazon EC2 F2 instances](https://aws.amazon.com/ec2/instance-types/f2/) and the [AWS News Blog on F2](https://aws.amazon.com/blogs/aws/now-available-second-generation-fpga-powered-amazon-ec2-instances-f2/)
- Model dimensions: public Hugging Face `config.json` files

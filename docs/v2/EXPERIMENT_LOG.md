# V2 experiment log

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Scale-preserving implementation progress

The new integer-only reference reaches 106/107 next-token agreement on calibration data. Compiler and RTL subtype 10 restore per-row scales with checked Q16 outputs, verified through AXI under backpressure. The existing RTL suite passes. Full checkpoint hardware quality remains open while the other Q16 vector operations and decoder lowering are implemented. See [the explicit contract and remaining work](SCALED_INTEGER_CONTRACT.md) and [calibration trace](evidence/scaled-integer-development/calibration-trace.json).


## 2026-11-29 — nonzero fixtures and pinned checkpoint

Code f8b591b fixes premature fractional-weight truncation and adds head8 RTL/compiler support plus pinned Stories260K quality and RTL fixture tooling. Verified 39 focused host tests, full RTL suite and the 16-step Yosys DMA assertion proof. The bounded proof assumes the harness reset/handshake constraints; it is not universal deadlock freedom. Memory study rerun: 36 cases, evidence archived under evidence/checkpoint-20261129. Current pretrained quality fails decisively; the host scale-aware diagnostic does not implement RTL quality. Historical evidence is retained with explicit supersession. Physical deployment is not approved by these results.


Negative results stay here.

## 2026-11-28 — Phase 0 bottleneck read (no new LLM sim)

**Setup:** Parse published `qwen3-performance.json` and `qwen35-performance.json`
cycle sums. No inference rerun.

**Result:** Compact→compute is −1.01% (Qwen3 short-a) and −3.35% (Qwen3.5
short-a). Balanced AXI-stress is +85.6% / +80.5%. Compute vs balanced under
stress is <0.1%.

**Interpretation:** Extra columns/lanes are not the first-order lever on these
tapes. Memory-system work is. Personality switching as a compile-time rebuild
cannot be the V2 adaptation story.

## 2026-11-28 — Dense runtime lane commit

**Setup:** Two-layer INT8 network, LANES=4. Idle kind 7 sets 4 lanes. While
busy, kind 6 requests 1 lane. Illegal 0-lane busy write. Descriptor write
while busy must not be ready.

**Result:** PASS (`sim/malleable_runtime_config_tb.sv`). First layer stays at 4
lanes, second layer commits to 1, one `config_transitions`, activations
unchanged, output matches the lane-independent integer reference (−24).
Historical 1000/100 autonomous bench still PASS.

**Limitation:** Does not move LLM tokens/s. Does not reconfigure OpenTPU.

## 2026-11-28 — Project revamp (compiler/optimizer/fabric)

**Setup:** Host compiler on llama/qwen/gemma/mistral metadata; LUT vs analytical
select; linear model fit on analytical labels; Icarus ping-pong, telemetry, LUT.

**Result:** Recorded in `tests/test_v2.py` and `make test-rtl`. Prefetch
schedules show nonzero analytical overlap. LUT matches the RTL policy
(prefill = full fabric, decode = 2×8 GEMV). Linear model trained on
analytical labels ranks 8×16 below 2×8 predicted latency on that same
estimator — not a claim of measured RTL speedup.

**Negative / not claimed:** No OpenTPU single-image masking. No physical FPGA
numbers. Learned model is not yet trained on Verilator counters.

## 2026-11-28 — Datapath build (vector, attention, DMA, block scale)

**Setup:** Icarus self-checking benches + Python goldens in
`verification/integer_ops.py`.

**Result:** Residual, RoPE, RMSNorm, streaming attention, block-scale acc, and
DMA overlap PASS. DMA 4 tiles, fill=compute=8: serial 73 cycles, ping-pong 46,
overlap 27. That hides latency; it is not extra DRAM bandwidth.

**Limitation:** Online softmax is a shift LUT, not IEEE exp. Context lengths
beyond the TB (6 tokens, dim 8) are not claimed. No OpenTPU masking.

## 2026-11-28 — Frozen-tape DMA overlap projection

**Setup:** `compiler/tape_overlap.py` reads published 2026-10-03 Qwen3/Qwen3.5
JSON. Per step: `compute_floor = useful_macs / (MCOLS*D)`, fill from
`dram_bound_cycles` and from `cycles - compute_floor`. Tile count =
`dependency_gap_count`. Closed-form ping-pong vs serial. No inference rerun.

**Result (per-step mean, not a new RTL tape):** Qwen3 compact short-a residual
model 38.0% cycle cut vs serial (6,186,768→3,836,408). Balanced AXI-stress
10.3% (11,402,622→10,229,881). Compute personality saves less because the MAC
floor is a smaller slice of the wall. Extra columns still do not remove the
~80% AXI-stress hit.

**Not claimed:** Board tokens/s, or that Verilator would match these percents
once a real double-buffer DMA exists.

## 2026-11-28 — LUT softmax vs float (dim 64)

**Setup:** Random int8 q/k/v, causal prefix, seed 20261128. Integer shift-LUT
vs `exp` softmax. Raw dots (RTL-like) and scaled (`dots>>6` vs `dots/sqrt(d)`).

**Result:** Raw unscaled dots often collapse both paths to argmax (seq 64/256
exact on this seed; seq 128 max abs 2). Scaled logits, where the LUT's 16-count
window matters: seq 64/128/256 max abs 8/6/9, mean abs 3.64/2.38/3.94, none
exact. The LUT gap is real; do not treat winner-take-all collapse as IEEE
softmax.

## 2026-11-28 — OpenTPU mask fail

**Setup:** Inspect pinned `otpu_mxu.sv` parameters and `ConfigMismatch`.

**Result:** Compact/balanced/buffered cannot be legal runtime masks of a
compute image without breaking frozen bit-exact traces. ADR-0010. V1
`Personality.config()` sizes unchanged.

## 2026-11-28 — Plan close-out (phases 2–11 in-repo, 12 unavailable)

**Setup:** KV cache Icarus, INT4 unpack, frozen-tape metrics, fusion
analytical delta, linear fit on ten Qwen3 cycle sums, eight-row table.

**Result:** KV persists across cfg_strobe. Fusion −24 analytical exposed cycles
on the tiny llama spec (not Fmax). Linear MAE 7.39e6 beats mean 1.01e7; LUT
stays default. Speculative decode off (stress util 0.103, dram-bound 0.413).
Eight rows in `docs/v2/architecture_comparison.md`. Quartus missing.

**Not claimed:** Board tokens/s, Qwen INT4 quality, OpenTPU bit-exact masks.

## 2026-11-28 — OpenTPU removed (ADR-0011)

**Setup:** Delete `third_party/opentpu`. `Personality.config()` returns a V2
fabric device. Generate compiles a legal schedule. Quality/Engine paths refuse.

**Result:** `tests.test_v2*` and `tests.test_llm_rtl` PASS. Named personality
sizes unchanged as fabric profiles. Historical evidence JSON is not rewritten.

**Not claimed (this entry):** Board tokens/s. Decode landed in the following entry.

## 2026-11-28 — Fabric integer greedy decode

**Setup:** `FabricEngine` quantizes HF-style tensors to INT8/INT4, then steps
RMSNorm, QKV, RoPE, streaming attention with append-only KV, SwiGLU, LM-head
argmax. `generate()` compiles prefill+decode schedules and runs this engine.

**Result:** `tests.test_fabric_decode` PASS (deterministic greedy, GQA, INT4,
Qwen q/k-norm). Not held-out. Not board.

**Not claimed:** Physical FPGA, IEEE softmax, Qwen3.5 DeltaNet / LFM conv.


## 2026-11-29 PR #13 integration

Reproduced the rejected-config state change and live residual fusion bug.
Added regressions and passed the first compiler-encoded AXI/GEMV round trip.
See [the audit](PR13_CRITICAL_AUDIT.md) and [the experiments](PERFORMANCE_EXPERIMENTS.md).

Verified graph-lowered vocabulary projection and signed greedy selection,
1/2/4/8-column GEMV, and real AXI prefetch overlap across four stall seeds.
Corrected RTL attention and RMSNorm negative rounding against the host.

All 19 RTL benches and 38 focused Python tests passed. Full host discovery
encountered missing optional dependencies and stalled in the existing
event-stream test. Stopped that run. Yosys structural checks passed for
five AXI/GEMV top configurations. No Quartus fit or board run was performed.

Chained two integrated GEMVs through ties-away INT8 requantization and
verified the packed bytes and the second projection over AXI.

## 2026-11-29 full RTL decoder

Icarus passed 1,448 differential words for two layers, four prompt and
four decode positions, including a second run that changes columns
while retaining KV. Completed 36 memory schedule cases and 54 fixed
scheduler cases. Resident weights improve complete inference cycles.
The Q10 SSM ties the fixed eight-column policy in device cycles and
adds measured host work. Bounded DMA safety passes at 16 cycles.
See [measured experiments](PERFORMANCE_EXPERIMENTS.md).

The full host suite did not pass. After installing optional dependencies
and retrying with compatible test-client versions, one web test still
stalled at client startup. The first reproducible legacy pytest failure
is the retired OpenTPU reference path called by the derived-weight
lineage test. The targeted compiler and integer runtime tests remain
independent of the retired backend. Historical inference runs and
protected splits were not repeated.

## Pinned checkpoint RTL smoke result

`make test-v2-checkpoint CHECKPOINT=/path/stories260K.bin` passed under Icarus 12: three prompt positions plus one autoregressive position, 1,026 reference words checked (two vocabulary-logit vectors and selected IDs). Uses 32,768 scratch words, 131,072 mock AXI words and HEAD_DIM=8. Per-position simulated cycles: 75,000; 66,850; 76,998; 77,115. This is a limited integer-contract smoke test, not a full layer-by-layer checkpoint differential or quality acceptance. No pretrained randomized-backpressure campaign is claimed. See [RTL log](evidence/checkpoint-20261129/checkpoint-rtl.log).

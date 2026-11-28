# V2 implementation roadmap

Research question: can a transformer-specialized FPGA fabric get near-specialized
latency across Qwen/Llama/Gemma/Mistral-class models via learned scheduling,
memory optimization, mixed precision, and runtime adaptation **without**
bitstream reload?

The dedicated Qwen accelerator stays a separate project. Qwen3 is a benchmark
here, not a hardcoded datapath.

## Priority order

1. End-to-end latency  
2. Decode tok/s  
3. TTFT  
4. Effective bandwidth / utilization  
5. Numerical accuracy (hard constraint)  
6. Resource efficiency  
7. Energy  

If a deterministic policy beats a learned one after overhead, keep the
deterministic default.

## Phase status

| Phase | Intent | Status |
| --- | --- | --- |
| 0 Audit / baselines / preserve V1 | This document set; tag `v1-four-personality-baseline` | **done** |
| 1 Unified runtime fabric | Dense pending-lane commits at layer boundaries | **started** (OpenTPU masks: documented fail, ADR-0010) |
| 2 High-performance memory | Double-buffer, DMA overlap, AXI metrics | **started** (synthetic Icarus + frozen-tape projection) |
| 3 Transformer engines | Reusable matmul/vector ops + metadata graphs | **started** (residual/RoPE/RMSNorm/SwiGLU) |
| 4 Streaming attention / KV | Tiled/online softmax; not full attn matrices | **started** (streaming + LUT-vs-float gap) |
| 5 Mixed precision / microscaling | After attribution; keep Qwen3 gates if reproducible | not started |
| 6 Operator fusion | Measure cycles, AXI, Fmax per fusion | **started** (host qkv+rope and residual+norm) |
| 7 Compiler / analytical scheduler | Legal descriptors; analytical baseline first | **started** (host compiler; not measured RTL labels) |
| 8 Learned optimizer | Cost model from measured counters; no LLM scheduler | not started (dense DQN is not this) |
| 9 Advanced inference | Speculative decode etc. only if bottlenecks say so | not started |
| 10 Verification | Every phase; legality checks never trust ML | ongoing |
| 11 Benchmarks / ablations | Eight architecture comparison rows | not started |
| 12 Physical FPGA | Cyclone V dense; Kintex-7 only via OpenTPU board docs | not started |

## Phase 1 remaining (after this commit)

1. Expose reserved kind-7 fields only with an ADR and tests.
2. Build **one** OpenTPU image at the compute personality (or measured max
   that fits) and emulate compact/balanced/buffered by masking columns/lanes
   **if** ISA traces stay bit-exact. If masking is illegal in that RTL, document
   the gap; do not fake runtime adaptation with rebuilds.
3. Assertions that config updates do not clear TMEM/DRAM/KV (LLM path).

## Phase 2 first measurements (do not skip)

For a fixed model/tape/accuracy:

- External bytes/token, AXI stall cycles, effective bandwidth, DMA util,
  scratchpad util, compute-starvation cycles, overlap percent.

Hypothesis from Phase 0: overlap and burst/outstanding-request tuning will
beat extra MXU columns on the published tapes. Implement the smallest DMA
or double-buffer change that can falsify that.

## Acceptance for any adaptive feature

Must beat the equivalent fixed architecture on the Phase 0 tapes (or a new
frozen tape) with the same numeric gates. Report accuracy deltas explicitly.
Never present Verilator tok/s as board tok/s.

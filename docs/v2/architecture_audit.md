# V2 Phase 0 — Architecture audit

Audited against repository `v1-four-personality-baseline`
(`d5069b35ba9790c08e7fdf776336c1de4fa9ec76`, `main` at the start of this work).
Nothing below is assumed from the V2 prompt; each claim was checked in tree.

## What exists

### Independent dense RTL (this repo)

| Module | Role | Status |
| --- | --- | --- |
| `rtl/int8_mac.sv` | Signed INT8 MAC, INT32 acc, overflow flag | Verified, numeric contract v0.1 |
| `rtl/int8_dot_product.sv` | Parallel lanes, packed lane 0 = LSB | Verified |
| `rtl/int8_tiled_accumulator.sv` | Multi-tile reduction | Verified |
| `rtl/int8_postprocess.sv` | Bias, ties-away requant, saturate, optional ReLU | Contract v0.2 |
| `rtl/malleable_accelerator_top.sv` | Autonomous multi-layer dense engine | Verified + Phase 1 runtime lanes |

Default personality: 4 layers, dim ≤ 64, 4 lanes. Two on-chip activation banks
ping-pong between layers (not DMA double-buffering of external memory). Host
interface is a board-independent 32-bit config port, not AXI.

Active-lane control (kind 6) already existed. Before this V2 change it was
idle-only (`cfg_ready = !busy`).

### OpenTPU LLM backend (vendored, pinned)

Path: `third_party/opentpu`, revision recorded in `docs/local-llm-platform.md`
as `15754e971b55591b91048c4c636023fe59b343e7`. Distinct numeric boundary:
FP32 RNE/FTZ plus block INT8/INT4/FP4. Do not patch it to match dense
ties-away requantization.

Contains MXU, VPU, DMA (LD/ST with chunk FIFO), ACT RAM, TMEM, AXI DRAM model,
board shell for Inspur YPCB-00338 (Kintex-7), `ol` kernel language, ISA.

Malleable wraps it in `malleable/llm/backend.py` (`CheckedRtlBackend`): Verilator
full-RTL plus independent ISA DRAM/TMEM checker, Lens profiles, AXI stall/latency
scenarios.

### Four personalities (compile-time, not runtime)

From `malleable/llm/records.py` and `docs/local-llm-platform.md`:

| Name | Matrix columns | Vector lanes | FIFO depth |
| --- | ---: | ---: | ---: |
| compact | 2 | 8 | 128 |
| balanced | 4 | 8 | 512 |
| compute | 8 | 16 | 512 |
| buffered | 4 | 8 | 1024 |

Shared: one slice, D=128, ACT_BLOCKS=128, TMEM/IMEM 65536, WIN=16, RPB=4, WPB=2,
tree MXU, PAIR disabled. Changing personality rebuilds the Verilator image.
There is no in-flight column/lane mask on the MXU in this repository.

### Compiler / optimizer

- OpenTPU: explicit `ol` layouts and ISA; programmer-scheduled, not autotuned.
- Dense host: `malleable/optimize.py` analytical tile/cycle predictor;
  `malleable/learning.py` small Double DQN over dense lane configs.
- LLM: `malleable/llm/optimization.py` legal quality-constrained selector over
  measured personality/format keys; predictor features include columns, lanes,
  AXI knobs. Controller evaluation requires the four INT8 personalities.
- Learned scheduling is host-side and does not write RTL configuration at
  layer or tile granularity.

### Memory subsystem (LLM path)

Generic two-channel 512-bit AXI simulation with latency, stall probability, and
bandwidth percent. OpenTPU DMA prefetches LD chunks into a DEPTH buffer. ACT RAM
is stationary for MM. This is not a measured physical memory controller in the
Malleable dense top. Dense weights/activations live in unpacked arrays, not AXI.

### Quantization

Dense: symmetric INT8, zero-point 0, per-output multiplier/shift. LLM: OpenTPU
block quantization, INT8 head retained with 4-bit matrices. Qwen3 production
quality uses a calibrated INT8 candidate; Qwen3.5 and LFM used raw INT8 for
standalone acceptance.

### Verification

- Icarus self-checking benches under `sim/` (`make test-rtl`).
- Verilator lint + Yosys structural synth for lane counts 1/2/4/8 (`make verify`).
- Python golden dense reference in `malleable/model.py`.
- OpenTPU ISA/FP/quant/compiler pytest plus `tests/test_llm_rtl.py`.
- Formal: not present for the Malleable dense top.
- Quartus projects exist only for `int8_mac` and `int8_dot_product` (Cyclone V
  5CSEMA5F31C6). `malleable_accelerator_top` is not a Quartus project.

### FPGA / physical

- Malleable Quartus: MAC and dot-product only; virtual pins; no board bring-up
  in this repo for the dense top.
- OpenTPU docs report Kintex-7 xc7k480t measurements (not reproduced here):
  default MCOLS=2 ~63% LUT; MCOLS=4 VPU_CL=4 closes with almost no WNS margin;
  LANES=16 documented as not routing on that part.
- AWS, HBM, AFI, and physical Malleable programming remain excluded from V1
  release policy.

### Transformer pipeline

LLM execution is whole-program OpenTPU kernels per token (prefill/decode), not
a Malleable-owned attention engine. RoPE, GQA, RMSNorm, SwiGLU, etc. live in
the pinned OpenTPU model kernels. There is no FlashAttention / online-softmax
RTL in `rtl/`.

## Known architectural limitations (verified)

1. LLM personalities are compile-time. Host “switch-personality” is a new
   build plus switching-cost accounting, not a fabric config write.
2. Dense top has no AXI, DMA, KV cache, or transformer operators.
3. Ping-pong banks are layer-granularity on-chip activations, not overlapping
   external prefetch.
4. Compact vs compute on published Qwen RTL tapes saves ~1–3% cycles; AXI
   stress inflates balanced cycles ~80%+. Memory delivery dominates compute
   width for those workloads.
5. Physical tokens/s, power, and Fmax for the dense top are unavailable.
6. Dedicated Qwen accelerator is a separate repository and is not in this tree.

## Branches / preserved implementations

Local `main` at audit start: `d5069b3`. Remote history includes
`codex/local-llm-platform`, `codex/model-aware-baseline`, SSM and F2
exploration branches. V1 is tagged `v1-four-personality-baseline`. Do not
delete historical evidence under `docs/evidence/`.

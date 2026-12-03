# V2 known issues (2026-11-30)

## Numerics and models

- Only Llama-style decoders with head_dim 4 or 8, no q/k-norm, vocab ≤
  65,535 and adjacent-pair RoPE run on the scaled path. Qwen3/Qwen3.5/LFM2
  are refused. HF checkpoints use half-split RoPE and would need a row
  permutation.
- Quality evidence is the host scaled decoder on Stories260K. RTL equality
  is shown on compiled fixtures, not on the full acceptance corpus.
- The legacy per-tensor contract (`fabric_execute.py`, vector subtypes
  1–9) fails pretrained quality. It remains only as regression coverage.
- The shift-LUT softmax in legacy `streaming_attention.sv` has no 1/√d and
  is approximate. The scaled path uses an exp table with 1/√d.

## RTL structure

- Scratch is a banked distributed-RAM (LUTRAM) memory with a replica per read
  port: about 7% of the VU47P at 12k words by the Yosys estimate. The large
  read-mostly regions (exp table, KV history) could move to block or UltraRAM
  with registered reads, which needs wait states in the vector unit. Not
  Vivado-confirmed.
- The legacy column GEMV, vector and attention operations exist only under
  `LEGACY_OPS=1`. `make formal-v2-dma` needs Yosys 0.34 or newer (`chformal -lower`).
- Packing, RMS scaling, SwiGLU, attention output and RoPE retire one element
  per clock; the division-free loops use `VECTOR_LANES`. Their divisions are
  now registered and exact (pipelined restoring dividers), which adds fill
  latency per vector (about +10% decode cycles at the Stories260K shape).
- `exec_mode` and `tile` in `CONFIG_UPDATE` are validated but not stored.
  Lanes and columns only operand-isolate the legacy column array.
- Orphan modules not instantiated by `v2_axi_top`: `kv_cache`,
  `pingpong_scratchpad`, `perf_counters`, `scheduler_lut`, `int4_unpack`,
  `block_scale_acc`, `int8_rmsnorm`. `dma_overlap.sv` is a timing model.
  `kv_cache.sv` aliases slots above 16 entries.
- Commands are host-driven, one at a time, with no on-device fetch.

## Tools and physical hardware

- Vivado out-of-context synthesis for the VU47P (2026-12-03) misses 250 MHz
  by 70.9 ns because of the per-element divisions in `v2_scaled_ops`;
  `scratch` maps to registers. See `evidence/f2-ooc/` and `NEXT_STEPS.md`.

- Yosys `synth-v2-axi` is structural (`proc; opt; memory_collect`), not
  technology mapping. No Vivado run, timing, resources or Fmax exist.
- The wide-port testbench model uses a fixed 12-cycle latency and its own
  LFSR stalls. Memory-pressure results are comparative, not an HBM model.
- No AWS F2 shell, HBM or host transport is integrated, and there are no
  board measurements.
- The Stories260K checkpoint cannot be downloaded in cloud sessions (Hugging
  Face is blocked by the network policy), so checkpoint-level re-runs need
  a local machine.

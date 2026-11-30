# V2 Phase 0 — Reusable, modify, replace

## Reuse directly

- `rtl/int8_mac.sv`, `rtl/int8_dot_product.sv`, `rtl/int8_tiled_accumulator.sv`,
  `rtl/int8_postprocess.sv` and `docs/numeric-contract.md` (dense INT8/INT32).
- Dense ping-pong activation banks and descriptor engine in
  `rtl/malleable_accelerator_top.sv`.
- Icarus benches under `sim/` and `make test` / `make verify` flow.
- Pinned OpenTPU as an execution/numeric boundary for current LLM kernels
  (ISA, MXU, VPU, DMA, AXI mem model, `ol` compiler). Do not silently retarget
  its arithmetic.
- `CheckedRtlBackend` bit-exact DRAM/TMEM checking and Lens counter extraction.
- Personality table as a **legacy software enum** until a unified binary exists.
- Quality gates, frozen suites, and published benchmark JSON (append-only).
- Host workbench, records, and legal decision machinery
  (`malleable/llm/optimization.py`) as the deterministic scheduler baseline.
- Dense `active_lanes` host programming in `malleable/backend.py`.

## Modify

- Dense top configuration port: runtime kinds 6/7 (done in Phase 1 start).
- Later: clock enables on unused dense lanes if synthesis shows power/timing
  benefit; measure first.
- LLM wrapper: map compact/balanced/compute/buffered onto masks of one max
  fabric instead of four Verilator builds (Phase 1 follow-on; not done).
- AXI scenario harness: add bytes/token, stall, overlap metrics required by
  Phase 2 (simulation counters already exist in partial form).
- Predictor/controller: treat unified fabric fields as actions only after RTL
  can apply them without rebuild.
- Quartus: add a project for `malleable_accelerator_top` when targeting
  Cyclone V; keep MAC/dot-product projects.

## Replace (not yet; only when measured)

- Four separately compiled OpenTPU uarchs, once a single MCOLS=8 / LANES=16
  (or resource-justified) image with runtime masks matches bit-exact ISA
  checks. Until then, keep the four builds.
- Dense unpacked weight/activation arrays, when a real DMA/AXI path exists.
- Host-only personality switching costs (`drain/program/reload/warmup/reprefill`)
  if in-flight config is proven cheaper; keep them as the fallback model.
- OpenTPU attention kernels, only if a Malleable streaming-attention engine
  matches numeric references and wins on cycles. Do not duplicate operators
  speculatively.

## Do not touch for V2 convenience

- Consumed held-out registries and LFM ten-run evidence.
- The separate Qwen accelerator repository (not present; do not add a
  submodule or copy).
- Dense overflow wrapping rules.
- Automatic merge to `main`.

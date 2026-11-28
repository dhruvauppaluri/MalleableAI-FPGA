# V2 known issues

- OpenTPU personalities still require a Verilator rebuild. ADR-0010: runtime
  MXU column/lane/FIFO masks are not legal on the pinned RTL.
- Dense kind-7 encodes 0/1 columns only; OpenTPU 2/4/8 columns stay profiles.
- Dense top still has no AXI/DMA/KV. Ping-pong is on-chip plus an analytical
  tape projection, not a hooked OpenTPU DMA.
- Tape overlap percents are closed-form models from frozen counters, not a
  new simulator run.
- LUT softmax disagrees with float softmax once scores sit in the LUT window
  (dim 64 scaled: max abs 6–9). Raw int8 dots often saturate both paths.
- `cfg_ready` during busy depends on `cfg_kind`. Hosts must present kind 6/7
  before expecting ready.
- Quartus does not compile `malleable_accelerator_top`.
- No physical power, Fmax, or board tokens/s for the Malleable dense engine.
- Full-release schema-v2 remains incomplete. V2 does not claim it passed.
- Icarus 12.0 is required for `make test-rtl`. Verilator/Yosys were not used
  for a claimed `make verify` pass in this cloud image.
- Phase 12: Quartus is not installed; no board tokens/s.
- Host analytical cycles on a tiny llama spec are not Qwen RTL tape cycles.
- `bytes_per_token` uses prompt_tokens + generated steps on the frozen tapes
  (weight traffic dominates).

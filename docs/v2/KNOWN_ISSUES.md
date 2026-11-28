# V2 known issues

- OpenTPU personalities still require a Verilator rebuild. Runtime fabric on
  the dense top does not change that.
- Kind 7 has no column/tile/precision fields yet; nonzero reserved bits error.
- Dense top still has no AXI/DMA/KV. Ping-pong is on-chip layer activations.
- `cfg_ready` during busy depends on `cfg_kind`. Hosts must present kind 6/7
  before expecting ready (the new runtime bench does this; the historical
  idle `cfg_write` task still works because idle ready is unconditional).
- Quartus does not compile `malleable_accelerator_top`.
- No physical power, Fmax, or board tokens/s for the Malleable dense engine.
- Full-release schema-v2 remains incomplete (controller quality, browser,
  CUDA/hybrid, final-source). V2 does not claim it passed.
- Standalone quality used context 128 / balanced / INT8; other contexts are
  not that gate.
- Icarus/Yosys/Verilator may be missing in a fresh cloud image; this session
  installed Icarus 12.0 to run `make test-rtl`. Verilator/Yosys were not used
  for a claimed `make verify` pass here.

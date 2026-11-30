# Audit note on the 2026-11-30 scaled acceptance (appended, results unchanged)

`results.json` in this directory is historical and is not modified.

- **Recomputation.** The figures were recomputed from
  `per_document_quality`: 2,722/2,799 = 97.2490% next-token agreement;
  NLL 2.106988 → 2.109470, a degradation of 0.11778%. All match the
  top-level fields and the gates (≥ 1,024 targets, ≥ 90%, ≤ 5%).
- **Hashes.** All five `source_sha256` entries match the source files at
  `54ebbf6`. `compiler/scaled_integer.py` has not changed since commit
  `09f5515`, which added `results.json`.
- **The `note_after_acceptance` field.** It says the only post-run
  change to a hashed source was constructor rejection of unsupported
  model families, RoPE scaling and biases. No hashed file differs from
  its recorded hash, so that change either predates the hashes or the
  note is stale. Either way, the recorded hashes bind the reported
  numbers to the current scaled-integer source. A re-run is still needed
  to restate the result on a later source; that requires the pinned
  checkpoint, which this cloud session cannot download.
- **Scope.** Quality was measured on the host `ScaledIntegerDecoder`. RTL
  equality with that decoder is shown on the compiled fixtures, not over
  this 2,799-position corpus.
- **Missing logs.** The ten log files referenced by
  `../scaled-integration/manifest.json` (checkpoint-mode0/2/3,
  full-rtl-suite, focused-host-tests, verilator-lint,
  yosys-structural-synthesis, bounded-dma-proof and both
  `simulator.log`) were never committed. The likely cause is the global
  `*.log` rule in `.gitignore`. Evidence logs under `docs/v2/evidence/`
  are now whitelisted. The archived Stories260K
  fixtures in `../scaled-integration/*-prompt-runner/` were replayed on
  2026-11-30 against the current RTL, and both pass bit-exactly at
  `stall_mode` 0 and 3. Those logs are in `../stream-20261130/replay/`.
  The 11-position, 122,760-word reconfiguration fixture was not committed
  and cannot be regenerated without the checkpoint.

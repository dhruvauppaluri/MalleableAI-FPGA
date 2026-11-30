# V2 project state

## Scale-preserving implementation progress

The new integer-only reference reaches 106/107 next-token agreement on calibration data. Compiler and RTL subtype 10 restore per-row scales with checked Q16 outputs, verified through AXI under backpressure. The existing RTL suite passes. Full checkpoint hardware quality remains open while the other Q16 vector operations and decoder lowering are implemented. See [the explicit contract and remaining work](SCALED_INTEGER_CONTRACT.md) and [calibration trace](evidence/scaled-integer-development/calibration-trace.json).


## Latest gate status — 2026-11-29

Fractional checkpoint packing is repaired (f8b591b). All RTL benches and 39 focused host tests pass with nonzero fixtures. Head dimensions 4 and 8 are supported and checked, including 2,632 reference words for head8. The pretrained Stories260K host integer contract **fails quality** (0/244 agreement). Scale-correct numerical execution is the immediate blocker; AWS F2 deployment acceptance is not closed. Prior random-weight evidence is superseded by the nonzero rerun recorded in NUMERICAL_VALIDATION.md. The pinned Stories260K RTL smoke also passes four positions and 1,026 reference-word checks against the current integer contract. No board tokens/s is known.


Updated 2026-11-29. The integration branch starts at PR #13 head
`0b8fab558e59460b674a337f8c72d2690321cc2c`. V1 archival evidence remains
frozen at tag `v1-four-personality-baseline`.

- The AXI target runs a compiler-generated two-layer INT8 GQA program
  from prompt IDs and parameter images to logits and greedy token feedback.
  All four prefill and four decode positions pass bit-exact differential
  checks. The stress run also checks a configuration change between
  positions and verifies both layers' final KV contents.
- The target supports independent 1/2/4/8-column GEMV, 16 physical lanes,
  and a batched GEMM command that reuses resident weights. The decoder
  prompt schedule still processes one causal position at a time.
- Measured weight residency and prefetch improve synthetic RTL inference
  latency. A same-clock full decoder experiment found equal execution
  cycles for the held-out fixed eight-column and tiny SSM policies.
- The executable decoder accepts batch one and four- or eight-element heads. The
  public checkpoint generation command still uses the host integer engine.
  Board deployment, physical memory banking, supported pretrained shapes
  and checkpoint-level numerical quality are open.

See [the implementation contract](RTL_INTEGRATION_GAPS.md),
[measured experiments](PERFORMANCE_EXPERIMENTS.md), and
[hardware readiness](HARDWARE_READINESS.md).

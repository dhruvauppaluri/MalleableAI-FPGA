# V2 known issues · 2026-12-17

## Scaled decoder

- The dense decoder supports head dimensions 4, 8, 16, 32, 64, 128 and 256,
  optional per-head Q/K RMSNorm, full or prefix RoPE, FULL and WINDOW layers, and
  4,096 positions by default. Streamed attention has isolated tests to 32K. A biased projection, convolution
  or recurrent layer requires further work. The local Qwen3 loader expects a
  single safetensors file. See [Qwen3 evidence](evidence/qwen3-q16/README.md).
- Large vocabularies require fused streaming. The optional compact tied
  format reuses head rows and needs signed byte differences plus a scale
  per token. The encoder rejects unrepresentable differences. External
  DMA addresses are still limited to 32 bits.
- SEQ_ATTEND shares each history across up to eight adjacent queries. Groups
  larger than eight still need multiple passes. STATE commit and rollback are available through the command port.
  [Paged sequences](handoffs/10-paged-attention.md) reserve their blocks up front.
  [Drafts](handoffs/11-tail.md) allow one owner per layer. [DDR migration](handoffs/15-migration.md)
  requires a 37-bit build and aligned whole-beat heads. Paged hints cover the first committed FULL block only.
- Product builds use LEGACY_OPS=0. The regression-only per-tensor path
  fails pretrained quality. The old kv_cache aliases slots beyond 16.
- The default path still submits each command. The tested ring needs a dedicated HBM port and host control wiring. CONFIG_UPDATE retains the accepted
  word for lane snapshot readback. The [vector output sweep](handoffs/08-vector.md)
  uses three scratch readers per lane. Additional memory replicas and
  multipliers need an updated hardware resource and timing check.

## Hardware evidence

The core alone meets 4 ns after routing at Qwen3 size, with 6 ps to spare and only at
2835e48; the next version missed ([handoff 38](handoffs/38-timing-250mhz.md)). Results vary
between placements, so treat 250 MHz as reached, not as safe.
The whole design has met 250 MHz in AWS's shell and [runs Qwen3-0.6B on the
card](evidence/f2-card-20261223/README.md), one sequence at a time and up to 64 positions.
Longer contexts, long soak runs and power are untested. The image supports a head size of 128 only.
The core's 32-bit data port reaches the first 4 GB of logical addresses only.
Yosys structural checks do not establish device mapping or frequency.
The simulation model uses synthetic stalls; use the card for throughput.
The shell runs the HBM ports on the core clock, so there is no converter. Its CDC report
lists single-bit crossings with an unsafe or unknown endpoint. All the critical ones
lie inside encrypted AWS or HBM blocks. The two that belong to this design are synchronized.

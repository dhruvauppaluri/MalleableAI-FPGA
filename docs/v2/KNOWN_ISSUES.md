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

Vivado 2025.2 OOC synthesis on F2 (2026-12-19) covers the current top at the
decoder size and at Qwen3 size (65,536 words, 128-component heads, 28 layers,
1 and 8 HBM lanes). Post-synthesis WNS at 4 ns is -4.70 ns (about 115 MHz);
250 MHz needs the structural cuts in
[the pre-place-and-route bottlenecks](F2_PRE_PNR_BOTTLENECKS.md). At Qwen3 size
block RAM is 67% before the shell, URAM is unused, and the attention `weighted`
accumulator (76,800 bits) sits in flip-flops and needs a Vivado dissolve setting
to elaborate. Out-of-context runs do not time the `command` port, so legality
paths are optimistic.
The [Stage 1b cuts](handoffs/34-registered-decode.md) and
[Stage 1c pipelines](handoffs/37-stage1c-pipelines.md) (2026-12-22) address these paths;
the figures above describe older RTL. Qwen3 size still misses 4 ns by 1.466 ns after synthesis.
Yosys structural checks do not establish device mapping or frequency.
The simulation model uses synthetic stalls. No F2 shell integration,
post-route timing or board throughput has been verified. The HBM clock
converter and CDC report remain open.

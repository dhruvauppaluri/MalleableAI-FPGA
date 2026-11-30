# V2 project state

## Scale-preserving acceptance passed — 2026-11-30

The scaled Q16 integer decoder passes a frozen, freshly authored Stories260K corpus of 2,799 teacher-forced targets. Next-token agreement is 97.25% and NLL degradation is 0.118%. Its floating reference matches pinned upstream llama2.c at all positions. The corpus contains no reused protected held-out or LFM ten-run evidence. Full results and checksums are in `evidence/scaled-acceptance/results.json`.

A five-layer compiler generated RTL tape passes 11 positions (three prompt plus eight generated) and 122,760 checks for intermediate values, logits, IDs and KV cache under changing configurations and variable AXI pressure. An independent pressure/seed run passed the same fixture. The user runnable `python -m tools.run_scaled_checkpoint` reads generated IDs from RTL simulation memory and was checked with text and ID prompts.

Corrected path cycle and traffic study covers 1/2/4/8 columns, nominal and congested memory. It records no prefetch overlap and no physical clock. F2 shell/host transport, memory mapping, timing closure, device resource use, power and physical tokens/s remain unverified. See `FULL_CORRECTION_PLAN.md`, `SCALED_INTEGER_CONTRACT.md`, and `F2_DEPLOYMENT_REQUIREMENTS.md`.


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
- The scale-preserving compiler supports batch-one Llama with head dimension
  4 or 8 on the tested dense architecture. `python -m tools.run_scaled_checkpoint`
  executes text or token-ID prompts through the RTL simulator and reads the
  generated IDs back from external memory. F2 board integration and physical
  timing/resource closure remain open.

See [the implementation contract](RTL_INTEGRATION_GAPS.md),
[measured experiments](PERFORMANCE_EXPERIMENTS.md), and
[hardware readiness](HARDWARE_READINESS.md).

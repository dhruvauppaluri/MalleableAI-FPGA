# V2 local plan audit · 2026-12-17

This tracks the [original task IDs](REMAINING_WORK_PLAN.md). The scaled
decoder supports head dimensions 4 through 256 in powers of two, independent
attention width and optional per-head Q/K normalization.

**Current throughput evidence.** The [28-layer trace](evidence/grouped-queries/qwen.txt)
matched 5,288,030 words in simulation. Four prompt positions took 28,341,211
cycles and one feedback position took 18,748,377 cycles. The [controlled
comparison](handoffs/09-qwen-vector.md) measured a 4.31% reduction in decode
cycles. A single feedback position cannot establish sustained throughput at
4,096 positions. Board tokens/s still require a measured clock and timed run.

| Plan | Verified locally | Remaining dependency or limit |
|---|---|---|
| 0.1–0.2 | Branch handoffs and this updated plan page | Owner review and merge of PR #22. External page publication is separate. |
| 1.1–1.4, 1.6 | [Six structural checks](handoffs/21-latches.md), registered score banks | Vivado at real dimensions, critical paths, RAM mapping, shell placement and CDC reports |
| 1.5 | [Bounded DMA, fabric, reader and adapter checks](handoffs/05-lane-ordering.md), [14-frame reader safety and queue witnesses](handoffs/27-reader-safety.md) | Reduced parameters and legal response assumptions. No unbounded proof. |
| 2.1–2.6 | Width, offline RoPE permutation, vocabulary tiles, [grouped reads](handoffs/16-grouped.md), compact tied head, 65,536-word scratch and 28 layers | Area and timing at this size. Query groups above eight take multiple passes. |
| 2.7–2.9 | [Corrected Q16](evidence/qwen3-correction/README.md) passed 1,203/1,245. [Two and 28 layers](evidence/local-expansion/README.md) matched real-weight references. | [Residual correction](handoffs/26-traffic.md) uses 2.48 times the streamed weight bytes. Validation grants no held-out release approval. |
| 3.1–3.3 | [Block mapping](handoffs/10-paged-attention.md), [owner reuse](handoffs/22-page-reuse.md), [eight draft positions](handoffs/11-tail.md) | Reserve blocks up front. One draft owner per layer. |
| 3.4 | [Qwen wait fell 2.31%](handoffs/06-qwen-prefetch.md). [Paged hints](handoffs/12-paged-hints.md) work on the first committed FULL block. | Keep hints optional. Qwen total cycles stayed flat. |
| 3.5–3.6 | [Prefix sharing](handoffs/13-prefix.md), [STATE snapshots](handoffs/14-snapshot.md), [migration](handoffs/15-migration.md) and [image layout](handoffs/17-image.md) | Parent stays pinned. No nested forks. Physical DDR routing requires the shell. |
| 3.7–3.8 | [Lane monitor and snapshots](TELEMETRY.md), directed 256-component tests | Physical performance counters need board checks. |
| 4.1–4.2 | [Reciprocal](handoffs/07-reciprocal.md), [vector sweep](handoffs/08-vector.md), [stream widths](evidence/local-expansion/README.md) | Vivado area and clock impact |
| 4.3–4.4 | [Ring](handoffs/19-ring.md) reduced host wait from 567 to 11 cycles | Connect the shell and tune burst, stripe and outstanding limits from F2 counters. |
| 5.1–5.2 | Head size 256, bounds and [rescaling contract](../adr/0013-experimental-kv-precision-ablations.md) | Production uses Q16. |
| 5.3–5.5 | [Frozen validation protocol](evidence/kv-validation/README.md) and [offline audit](handoffs/23-study-audit.md) | Expanded measurements in progress. Format changes require a production ADR. |
| 6.1–6.4 | Per-layer RoPE, gain and embedding folds, integer GeGLU fixtures | Gemma checkpoint, fresh quality gate and reduced real-weight RTL |
| 7.1–7.4, 8.1–8.4 | [Synthetic convolution and DeltaNet comparisons](evidence/local-expansion/README.md) | LFM2 and Qwen3.5 weights, fresh splits and accepted state arithmetic before integration |
| 9.1–9.5 | [Simulator load, execute, poll, collect](handoffs/20-transport.md) | F2 shell, physical transport, benchmark matrix, Stories260K and Qwen runs. Paid steps need individual approval. |
| 10.1–10.4 | [Proposed routing rules](../adr/0016-integer-expert-routing.md) and standalone expert selector | Accept routing and reserved fields before indirect streaming. Qualify an MoE checkpoint. |
| 11.1–11.3 | [Bounds](../adr/0014-sequence-state-engine-and-memory-lanes.md) and isolated attention at 8K, 16K and 32K | Default is 4K. Longer model runs require capacity checks. 64K and 128K require a storage and arithmetic decision. |
| 12 | Draft and snapshot primitives | Future options include INT4, speculative model integration, learned scheduling, larger models and V3 hardware. |
| 13.1–13.4 | [Issues](KNOWN_ISSUES.md), [next steps](NEXT_STEPS.md), regression-only markings, host dependencies and CONFIG_UPDATE readback | Keep legacy paths isolated. |

Use the linked handoffs for fixture sizes and commands. Never rerun consumed
quality splits. Earlier handoffs record the state at their commit.

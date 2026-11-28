# V2 experiment log

Negative results stay here.

## 2026-11-28 — Phase 0 bottleneck read (no new LLM sim)

**Setup:** Parse published `qwen3-performance.json` and `qwen35-performance.json`
cycle sums. No inference rerun.

**Result:** Compact→compute is −1.01% (Qwen3 short-a) and −3.35% (Qwen3.5
short-a). Balanced AXI-stress is +85.6% / +80.5%. Compute vs balanced under
stress is <0.1%.

**Interpretation:** Extra columns/lanes are not the first-order lever on these
tapes. Memory-system work is. Personality switching as a compile-time rebuild
cannot be the V2 adaptation story.

## 2026-11-28 — Dense runtime lane commit

**Setup:** Two-layer INT8 network, LANES=4. Idle kind 7 sets 4 lanes. While
busy, kind 6 requests 1 lane. Illegal 0-lane busy write. Descriptor write
while busy must not be ready.

**Result:** PASS (`sim/malleable_runtime_config_tb.sv`). First layer stays at 4
lanes, second layer commits to 1, one `config_transitions`, activations
unchanged, output matches the lane-independent integer reference (−24).
Historical 1000/100 autonomous bench still PASS.

**Limitation:** Does not move LLM tokens/s. Does not reconfigure OpenTPU.

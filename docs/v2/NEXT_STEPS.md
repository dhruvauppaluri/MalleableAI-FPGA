# V2 next steps

1. Keep this branch off `main`. Do not rerun held-out/LFM benches.
2. OpenTPU single-image masks are a documented fail (ADR-0010). Do not fake them.
3. Optional: wire tape-derived fill/compute latencies into `cost_model.estimate`.
4. Dense KV-cache / ping-pong for attention tiles (not OpenTPU TMEM rewrite).
5. No on-chip MLP/RL until those have numbers.

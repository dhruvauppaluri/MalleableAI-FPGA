# Cache shifts in the right channel order, 2026-12-29

The byte cache (ADR-0019) lost math problems because `tools/calibrate_kv8.py` wrote the shifts of values in the rotary order of keys. How it was found,
and the rules fixed beforehand: [MATH-LOSS.md](../quality-tasks/MATH-LOSS.md).

2,000 problems of the training part of GSM8K, used for nothing else, one run each ([confirm.json](confirm.json)):

| Model | Right | Against the original, 95% interval | Against the old shifts |
|---|---:|---:|---:|
| Original, float32 | 65.75% | | |
| Integer, old shifts | 62.75% | -3.0 points [-5.0, -1.1] | |
| **Integer, corrected shifts** | **65.90%** | **+0.2 points [-1.6, 1.9]** | **+3.2 points [1.4, 5.0]** |

- The repair counts by the rule: its gain over the old shifts lies above zero. No loss beyond 2 points is found against the original.
- The old loss is smaller here than the 5.2 points on the test part. Other problems, and the intervals overlap.
- `qwen3-0.6b-shifts.npy` are the corrected shifts, `order-only.npy` the old ones with only the order corrected, `follow.json` the search for the cause.
- **Not yet on the card.** This is the exact integer model in software. All card results up to this date, and the quality tests in
  [quality-tasks](../quality-tasks/README.md), are with the old shifts. Speculation and speed have to be measured again with the new ones.
- The original ran on an NVIDIA GPU, the integer model on a Mac; both got identical prompts.

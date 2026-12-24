# Installment 18 · Freeze the expanded Qwen3 experiment

The [validation protocol](../evidence/kv-validation/README.md) and three
split digests precede the measurements. The driver now records the native
binary hash and runtime versions and checks minimum sample sizes. The
earlier pilot remains separate. Its two historical source hashes for
scaled_integer.py and qwen_checkpoint.py differ from the committed versions.

The rebuilt 28-layer RTL matched 5,288,030 words. The saved
[counters](../evidence/grouped-queries/qwen.txt) match installment 9,
including 18,748,377 decode cycles. The 24 local RTL checks also passed.
The broader regression and deeper formal checks are still in progress.

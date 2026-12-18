# ADR-0013 validation protocol

Freeze the three UTF-8 files listed in pilot.sha256 before scoring.
Each contains 22 original passages written for this experiment, with
English prose, arithmetic, technical tasks and multilingual samples.
They are synthetic validation material. They cannot establish public
benchmark performance or release approval. No complete tokenized passage
matched another split here or the local Qwen3 Q16 and correction text
fixtures. Each line starts a new context. Score every next token without
special tokens. The local Qwen3 tokenizer gives 1,105 factor targets,
1,118 calibration targets and 1,141 confirmation targets.

Use the pinned Qwen3-0.6B checkpoint at c1899de289a04d12100db370d81485cdf75e47ca,
all 28 layers, corrected projections, eager FP32 and the native integer
projection helper. Run Q16 first. A failed Q16 gate stops the study.
Measure A1 (K16 in blocks of 64), A2 (V8 per token/head), A3 (Q16 integer
query compressed to INT16 per head), and A4 (online rescaling) separately.
Every gate requires at least 90% top-one agreement with FP32 and no more
than 5% mean NLL degradation. Combine all passing factors for C1. Freeze
the zero-based layer fallback list where relative context L2 error exceeds
1% on calibration. Score C2 once on the independent confirmation passages.
No validation-based tuning. Keep production Q16 pending a separate decision.
No host measurement is an RTL counter.

The driver is sim/qwen_ablations.py with --validation. Preserve the
original inputs and results after execution. The run reserves its output
before the first model evaluation. Do not rerun a consumed split.

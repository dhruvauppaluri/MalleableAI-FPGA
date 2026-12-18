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

## Results · 2026-12-17

All eight [records](ablations.jsonl) passed. The first six use the same
factor split. C2-calibration measures the combined configuration before
fallback. C2 uses [the frozen selection](selection.json) from 6623755 on
independent confirmation passages. The last two rows have different
references, so their difference cannot measure the benefit of fallback.

| Run | Matches / targets | Agreement | FP32 NLL | Candidate NLL | NLL change |
|---|---:|---:|---:|---:|---:|
| Q16 | 1,049 / 1,105 | 94.93% | 3.800437 | 3.804746 | +0.1134% |
| A1 | 1,050 / 1,105 | 95.02% | 3.800437 | 3.803567 | +0.0824% |
| A2 | 1,051 / 1,105 | 95.11% | 3.800437 | 3.803104 | +0.0702% |
| A3 | 1,047 / 1,105 | 94.75% | 3.800437 | 3.804911 | +0.1177% |
| A4 | 1,053 / 1,105 | 95.29% | 3.800437 | 3.803993 | +0.0936% |
| C1 | 1,047 / 1,105 | 94.75% | 3.800437 | 3.805420 | +0.1311% |
| C2-calibration | 1,089 / 1,118 | 97.41% | 3.600662 | 3.605094 | +0.1231% |
| C2 | 1,095 / 1,141 | 95.97% | 3.712069 | 3.721885 | +0.2644% |

Keep production Q16. The host experiment supports further evaluation of
C1 and C2. It measures neither FPGA traffic nor the hardware cost of
scaling, online normalization or fallback. No alternate format is approved
for RTL. The separate [projection traffic study](../../handoffs/26-traffic.md)
measures residual correction with production Q16 KV storage.

Run `.venv/bin/python -m unittest tests.test_kv_evidence` from the repository
root to audit the saved data without inference. [Provenance](provenance.json)
identifies the frozen code, checkpoint, tokenizer and native helper. All
three splits are consumed. The SHA-256 of ablations.jsonl is
ed8a82164433a30b638307a963f441fee9f579eaf656f8d7f578a6fd31b39f9f.

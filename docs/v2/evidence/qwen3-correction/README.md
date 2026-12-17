# Qwen3-0.6B corrected Q16 path

These measurements predate compact tied lookup and four-token correction.
See the [subsequent integrated tests](../local-expansion/README.md) for current coverage.

The opt-in residual projection passed plan item 2.7 on 34 fresh, frozen
documents. The host model agreed with FP32 on 1,203 of 1,245 teacher-forced
targets (96.63%, minimum 90%). Mean NLL went from 3.394133 to 3.393624
(−0.015%, allowed increase 5%). See validation.json for checkpoint,
tokenizer, split and implementation hashes. These passages are consumed.
Do not reuse them for tuning or evaluation. This is validation evidence,
not a held-out release decision. The original 108/129 diagnostic used
different passages and remains a failed baseline.

## Cost and equivalence

Set residual_projection=True or use --corrected. Each internal projection
uses two INT8 weight images and three products, W0X0 + W1X0 + W0X1.
The head remains single-pass. Embedding and head share the checkpoint
tensor but use separate physical encodings. Corrected prefill uses at
most two slots. The full fixture used 418,761,942 external words versus
308,317,398 originally, 65,531 scratch words and 9,347 commands.

With prompt IDs 151643 and 9707 and one feedback position, Verilator
matched 656,304 words for two real layers and 3,172,818 for all 28.
The two reported steps count synchronization boundaries. The paired
full run took 69,995,525 simulated prefill cycles and 65,943,124 feedback
cycles. Its expected values matched the single-query run in order, with
some different addresses. On identical synthetic fixtures, pairing cut
sequence reads from 7,680 to 3,840 beats with 1,280 writes in both.
Sharing covers two queries at a time. No board performance is inferred.

Run make test-v2-qwen-checkpoint QWEN_FLAGS=--corrected or
make test-v2-corrected-full with PYTHON=.venv/bin/python and
QWEN_CHECKPOINT pointing to the local checkpoint. For synthetic coverage
use test-v2-gqa and test-v2-local-global. The stored quality record can
be checked offline with tests/test_qwen_evidence.py without rescoring.

## Other local coverage

All 116 host tests passed. The RTL regression emitted 132 PASS lines.
Four-lane directed checks and partial rotation ran separately. The full
paired simulation preceded the lane readback change. The smaller real
fixture and regression include that change. Four bounded SAT checks
passed. Yosys reported loop variable latch warnings. Vivado timing,
resource use and F2 performance remain unverified.

ADR-0013 A1 through A4 and C1 passed on 112 targets. Calibration selected
zero-based fallback layers 3, 14 and 25 at 1% relative error. C2 matched
130/133 on separate passages. Keep Q16 in production pending broader
validation and hardware evidence. All pilot documents are consumed.
Local/global RoPE, partial rotation and GeGLU are synthetic checks.
Sequence paging and expert routing have host oracles only. Neither
introduces new device commands. Additional family checkpoints, hardware
paging, wider compute, command fetching and longer context qualification
remain open.

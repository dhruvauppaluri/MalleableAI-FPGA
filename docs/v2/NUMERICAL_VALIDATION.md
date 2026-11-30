# Numerical validation

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Scale-preserving implementation progress

The new integer-only reference reaches 106/107 next-token agreement on calibration data. Compiler and RTL subtype 10 restore per-row scales with checked Q16 outputs, verified through AXI under backpressure. The existing RTL suite passes. Full checkpoint hardware quality remains open while the other Q16 vector operations and decoder lowering are implemented. See [the explicit contract and remaining work](SCALED_INTEGER_CONTRACT.md) and [calibration trace](evidence/scaled-integer-development/calibration-trace.json).


## Authoritative checkpoint gate — 2026-11-29

Gate **FAILS** for current V2 integer execution. Artifact: [checkpoint results](evidence/checkpoint-20261129/stories260k_quality.json). Stories260K is pinned to Hugging Face `karpathy/tinyllamas` revision `cbffbc90324256436c13dc6b4592c82c1e716354`, `stories260K.bin` SHA256 `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`. Tokenizer SHA is recorded alongside it. Shape: width64, FF172, 5 layers, 8 query/4 KV heads, head8, vocabulary512.

Reproduce with NumPy and SentencePiece installed:

```sh
PYTHONPATH=. python3 sim/validate_v2_checkpoint.py /path/stories260K.bin /path/tok512.model --require-pass
```

The command exits nonzero on the failing current contract. `make test-v2-checkpoint-quality CHECKPOINT=/path/stories260K.bin TOKENIZER=/path/tok512.model` enforces the same gate; the final run returned make status 2 for the expected quality failure. A passing diagnostic would still require a larger frozen acceptance corpus and independent reference validation before release. Three newly authored calibration texts (107 positions) select logit temperature; six separate authored evaluation texts (244 positions) measure quality. No protected historical splits are used. Current V2: 0% agreement, perplexity 335.6167 vs FP 9.7252, NLL degradation 155.68%. Required gates remain >=90% agreement and <=5% NLL degradation. This is a small diagnostic corpus, not broad language-model certification.

INT8 weight-only with floating activations achieves 98.77% agreement. Scale-aware INT8 matvec with floating vector operations reaches 96.51% agreement and 0.244% NLL degradation on a separate 229-position authored corpus. These are host diagnostics, not executable RTL contracts or passed hardware quality gates.

The fractional-weight packing defect invalidates prior zero-weight synthetic quality evidence below. The corrected 48-position synthetic rerun achieves 70.83% agreement; greedy sequences first diverge at positions 3, 0, 1. See the archived nonzero synthetic JSON. Historical entries remain for provenance; they do not supersede this failure.


At the pinned PR head, checkpoint loading and packing, embedding lookup,
RMSNorm, Q/K/V, RoPE, causal GQA, shift-LUT softmax, attention accumulation,
output projection, residuals, gate/up/SiLU/SwiGLU/down, final normalization,
vocabulary projection, argmax and KV append all execute on the host.
RoPE coefficients are generated using host floating-point trigonometry.
Causality for single-token decode follows from appending only the current
token and iterating cached tokens through that position. FP4 decode is
compile-only. Several arithmetic primitives have independent RTL tests.
See `malleable/llm/fabric_execute.py:45–153` and
`malleable/llm/runtime.py:63–94`.

At seed 20261128, head dimension 64, Q/K/V integers in [-8, 8] and a causal
mask through half the sequence, the scaled floating-point comparison has
maximum absolute INT8 output error 8, 6, and 9 for sequences 64, 128 and 256.
Run `python3 -m unittest tests.test_v2_phase2.LutSoftmaxGapTests` to
reproduce the mismatch assertion. The comparison uses the same integer Q/K/V
and scales dot products into a meaningful softmax score range. This
isolates the approximation from checkpoint quantization.

The hardware v1 fixture matches signed INT32 reductions of +15 and -15 with
both one and three active lanes. Existing dense tests cover saturation,
bias, and ties-away rounding. The integrated
two-layer fixture now compares all operator boundaries, logits, KV and
selected IDs to the integer golden at every position. Fresh pretrained
quality measurements still require a supported checkpoint. Retain frozen legacy quality
records and keep their consumed splits out of new experiments.

The RTL attention and RMSNorm slices originally truncated negative
fractional divisions toward zero. Tests reproduced attention zero for a
true -0.5 average and RMSNorm -94 and -31 where the host floor contract
returns -95 and -32. The repaired kernels floor signed quotients. Attention
score-max rescaling now widens the product before an arithmetic shift. The
late-max regression exercises 1,025 negative-value updates before a
rescale that overflows a signed INT32 product. The argmax integration test
exercises an all-negative logit vector with a tie and returns the first
maximum index.

Integrated requantization maps the first three raw logits -60, -45, and
-15 to -30, -23, and -8 at multiplier 1 and shift 1. RTL packs the three
values with a zero high byte. A following GEMV reads that scratch word
directly and returns -61 through AXI. The test exercises negative halfway
rounding and a partial output word.

## Fresh synthetic floating-point diagnostic

`PYTHONPATH=. python3 sim/validate_v2_numerics.py` calibrates scalar alignment
on weight seed 101 and evaluates seeds 103, 107 and 109 on 48 teacher-forced
positions. Signed integer and floating logits agree on 3 of 48 argmaxes.
Calibrated logit MAE is 0.07326 and the two layer-boundary MAEs are 0.02500
and 0.02500. The greedy sequences diverge at the first position for all
three seeds. Random teacher-forced target perplexities are 32.00 and 32.52
for integer and float. These random-weight results expose substantial
numeric disagreement. They do not qualify a checkpoint or provide
language-model perplexity evidence. No protected or consumed split ran.

### Scale-loss evidence

`malleable/llm/fabric_execute.py:15` computes the floating weight quantization scale but returns only packed weights and a worst-case integer multiplier/shift. `verification/integer_ops.py:137` derives that shift from row L1 bounds, independent of real activation/output scales. Residual addition (`verification/integer_ops.py:31`) combines these differently scaled outputs directly, while attention scores (`:59`) lack the corresponding real Q/K scale and head-dimension factor. These are concrete scale-contract gaps. The diagnostics isolate their likely significance without establishing a complete hardware correction.

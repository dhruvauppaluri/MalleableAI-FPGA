# Numerical validation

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

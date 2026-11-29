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
bias, and ties-away rounding. Full RTL logits, per-layer activation error,
next-token agreement, perplexity, and multi-token divergence remain
unmeasured. Use the two-layer GQA integer fixture first, then fresh
calibration and separate evaluation data. Retain frozen legacy quality
records and keep their consumed splits out of new experiments.

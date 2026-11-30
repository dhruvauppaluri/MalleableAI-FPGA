# ADR 0012 — Scale-preserving transformer integer contract

Accepted for implementation as an opt-in numerical contract. The existing dense INT8 multiplication and INT32 accumulation semantics are preserved.

The failed pretrained quality gate demonstrates that independent per-tensor worst-case shifts discard scale relationships required by residuals, nonlinear functions and attention. The corrected decoder uses per-row INT8 weights with Q30 scale metadata, dynamically quantized INT8 matrix inputs and signed Q16 vector activations. Scalar/vector intermediates use explicitly sized wide integers, round to nearest with ties away from zero and reject out-of-range outputs. Offline floating-point table/weight preparation is permitted. Runtime transformer arithmetic is integer-only.

A distinct compiler entry and opcodes select the scaled operations. Version-1 programs retain their existing arithmetic. Reference and RTL must agree on lookup-table indexing, epsilon, integer square root, pairwise RoPE, score scaling and causal cache layout. Unsupported architectures/shapes are rejected explicitly.

The wider activation storage and additional scaling operations increase resource and memory costs. Performance must be measured after numerical acceptance. See docs/v2/SCALED_INTEGER_CONTRACT.md for the concrete format and instruction layout, and docs/v2/FULL_CORRECTION_PLAN.md for acceptance dependencies.

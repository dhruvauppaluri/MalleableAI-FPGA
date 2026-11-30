# Scale-preserving integer contract proposal

The opt-in `scaled-q16-v2-prototype` uses signed Q16 activations and residuals, INT8 matrix weights, INT32 dot products, and Q30 per-row weight scales. Offline packing generates constants and tables. Runtime reference arithmetic uses integer operations. The existing packed INT8 contract remains version 1.

## Arithmetic

A vector integer represents its value divided by 65536. Each weight row is rounded to INT8 using its maximum absolute weight divided by 127. The resulting real weight scale is encoded in Q30. Before a matrix operation the activation step is `max(1, ceil(max(abs(x))/127))` in Q16 units. Signed division rounds to nearest with ties away from zero. The matrix output is `round(accumulator * row_scale * activation_step / 2^30)` in Q16.

RMSNorm uses an integer square root of the mean squared Q16 input plus the encoded epsilon. Gains use signed Q16. Residuals add equal-scale Q16 values. RoPE uses offline Q30 cosine and sine tables. Attention scores include inverse square root of head dimension. Stable softmax subtracts the maximum and indexes a Q30 exponential table at 1/256 increments over [0,16]. SwiGLU uses the same table for sigmoid, then two rounded Q16 products. Values below the exponential table range use its final entry. This approximation requires evaluation at larger contexts.

The reference raises on observed activation, accumulator and projection-product overflow. Comprehensive intermediate overflow checking and a range proof remain required. Wider vector storage increases scratch and external traffic, and must be included in performance comparisons. This is an explicit engineering choice for the prototype.

## Implemented hardware operation

VECTOR_OP subtype 10, `scaled_requantize`, consumes INT32 accumulators at source, Q30 row scales at auxiliary and one positive activation step at extra. Count specifies the number of rows. Destination receives one Q16 word per row. All addresses and counts use the existing 16-bit descriptor fields. The compiler requires initialized inputs and nonoverlapping output.

The implementation computes a signed 96-bit product, rounds ties away from zero and reports completion error for negative scale metadata, zero activation step or an out-of-range INT32 output. A zero weight scale is legal for an all-zero row. Failure suppresses the failing write. Earlier rows may already have been written, so failed output buffers must be discarded. Runtime inference must stop on command error.

This command is integrated through the compiler, top-level decoder, scratchpad, completion path and AXI testbench. The new reference's normalization, activation quantization, RoPE, attention, SwiGLU and residual arithmetic still need RTL implementations and decoder lowering. The complete checkpoint remains on the failing version-1 hardware contract.

## Evidence

`sim/trace_v2_scales.py` uses the existing three calibration texts, 107 positions, without accessing protected historical splits. The old integer model agrees on 1/107 predictions. The new integer reference agrees on 106/107 with NLL degradation -0.1598%. These are calibration diagnostics. Fresh acceptance follows implementation freeze.

Layer mean absolute errors for legacy execution after fitting an oracle scale are 0.21039, 0.40900, 0.59690, 0.85451, 1.14170. New-reference errors are 0.00630, 0.01078, 0.01575, 0.02322, 0.03848. The trace also records projection and normalization errors.

`make test-v2-scaled-requantize` verifies signed ties, INT32 boundaries, overflow rejection and zero-scale rejection, then executes a compiler-generated AXI program under stall mode 3. That program completes in 54 simulated cycles with four checked output words. Full existing RTL regressions pass after the integration change. Synthesis and Fmax for the added wide multiply are pending.

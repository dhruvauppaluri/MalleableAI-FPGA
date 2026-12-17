# ADR 0013 — Experimental KV precision and softmax ablations

Accepted for experimental development (owner direction, 2026-12-15); not for production. Not started: it waits for the Qwen3-0.6B Q16 baseline. ADR-0012 remains the execution contract, and Q16 stays the default and fallback format for every layer.

## Context

V2 stores keys and values as Q16 words (4 bytes per element). Softmax takes two passes; pass-1 scores stay in an on-chip buffer, so K and V are each read once, but the buffer grows with context (`SCORE_WORDS` × 72 bits per attending head). For Qwen3-0.6B at 4,096 positions that is about 0.94 GB of KV reads per token against 0.60 GB of INT8 weights (`docs/v2/SEQUENCE_STATE_ENGINE_PLAN.md`, section 3). K16 and V8 reduce bytes; online softmax removes the score buffer, which is what bounds context on chip. The V1 Qwen3 diagnostic study found key-cache quantization to be the largest single quality loss: bypassing it raised agreement from 83.59% to 91.41%, while bypassing value-cache quantization reached only 84.38% (`docs/qwen3-precision-attribution-results.md`; ADR-0006 lists INT16 block cases for keys and queries).

## Decision

1. **Baseline first.** Qwen3-0.6B must pass its fresh-split quality gate under the existing Q16 semantics before any run below.
2. **Independent ablations.** Each factor is changed alone against that baseline on the same fresh split:
   - A1: K as INT16, symmetric, one scale per block of 64 or 128 elements.
   - A2: V as INT8, one scale per token per KV head.
   - A3: queries quantized to INT16 with one step per head for the Q·K product.
   - A4: single-pass online softmax. Process scores in causal order. Initialize the maximum to the first Q16 score and both sums to zero. For each score s, let m be the old maximum and n = max(m, s). Define E(d) as the existing Q30 exponential table at min(4096, round(d / 256)). For the denominator D and each signed numerator N, first round D × E(n − m) / 2^30 and N × E(n − m) / 2^30 independently. Then add E(n − s) and E(n − s) × V respectively, and set m = n. Use exact intermediates (at least 106 signed bits for the numerator product), round nearest with ties away from zero, and divide N by D with the same rounding only at the end. Reject an empty window.
3. **Combination.** Only factors that pass alone are combined (C1). Layers that fail in C1 fall back to Q16 per layer (C2). Fallback choices are made on a calibration split and confirmed on a separate validation split.
4. **Gates.** The repository's existing thresholds apply; for Qwen-class models, at least 90% next-token agreement and at most 5% NLL degradation. Only fresh, never-used splits are used. Consumed held-out data is not rerun.
5. **Records.** Every run is recorded, pass or fail, with checkpoint, split, source and fixture hashes, and the measured `seq_read_beats` counter when running RTL (mark unavailable on host).

## Hardware consequences

- Formats are a per-layer descriptor field of the sequence state engine (ADR-0014). Q16 remains selectable for every layer.
- Scales are applied after the dot product: score = scale_k × (q · k); the V scale folds into the probability. The reference model and the RTL must agree bit-exactly for each format.
- A 16×16 Q·K product fits one DSP48E2, where a 32×32 Q16 product needs about four.
- Bound proofs (accumulator widths) are restated for each format before RTL depends on it.

## Consequences

If none of the factors passes, V2 keeps Q16 KV, and 128K contexts for Qwen3-0.6B need DDR4 tiering instead of compression. Adopting any format for production requires a later ADR that accepts it with its evidence.

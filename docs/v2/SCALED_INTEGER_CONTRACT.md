# Scale-preserving integer contract

The opt-in scaled decoder uses signed Q16 activations and residuals, signed INT8 matrix inputs and weights, INT32 dot products, and Q30 per-row weight scales. Offline packing generates constants and tables. Runtime transformer arithmetic uses integers. Existing packed INT8 commands retain their version-1 arithmetic.

## Arithmetic

A Q16 word represents its signed integer value divided by 65536. Offline packing rounds each weight row to INT8 using the row maximum absolute weight divided by 127 and encodes the row scale in Q30. All-zero weight rows have scale zero. Before a matrix operation the activation step is `max(1, ceil(max(abs(x))/127))` in Q16 units. Each activation is divided by the step and packed as signed INT8. Runtime signed division rounds to nearest with ties away from zero. The matrix output is `round(accumulator * row_scale * activation_step / 2^30)` in Q16.

RMSNorm divides the product of the Q16 input and Q16 gain by `max(1, isqrt(floor(sum(x²)/count) + epsilon_q32))`. Residuals add equal-scale Q16 values. RoPE rotates adjacent channel pairs with offline Q30 cosine and sine tables and rounds the result to Q16.

Attention first divides the query–key integer dot product by 65536, then multiplies by the Q30 inverse square root of head dimension and divides by `2^30`. The Q30 scale constants for four- and eight-element heads are 536870912 and 379625062. Stable softmax subtracts each score from the maximum and indexes the Q30 exponential table with `min(4096, round(distance/256))`. Attention divides each probability-weighted sum of values by the sum of probabilities to produce Q16. SwiGLU indexes the same table with the rounded absolute gate value. For negative inputs it uses the complement of the positive Q16 sigmoid. It rounds the gate–sigmoid product and the subsequent product with the up projection separately. Inputs beyond the exponential table range use its final entry.

For the supported shapes, the GEMV input and weight magnitudes are at most 127 and a projection has at most 65535 columns, so each INT32 dot product fits. The maximal magnitude of a legal signed INT32 accumulator times two positive signed INT32 scales is below `2^93`, which fits the 96-bit restoration product. The RMS sum is at most `65535 × 2^62` and its mean plus unsigned epsilon fits in 64 bits. An attention head has at most eight Q16 inputs and at most 4096 positions, so its dot product and numerator for score scaling fit in 96 bits, its sum of Q30 probabilities fits in 43 unsigned bits, and each probability-weighted signed sum fits in 75 bits. The wide RoPE and SwiGLU products fit in 96 bits. The reference and RTL check the signed INT32 destination range where a result can exceed it.

## Command encoding

The 128-bit descriptors use bits 7:0 for the opcode, 15:8 for the completion tag, and 23:16 for the subtype on these operators. Source, destination, count, auxiliary, extra and table are unsigned 16-bit fields in bits 39:24, 55:40, 71:56, 87:72, 103:88 and 119:104. Unused fields are zero. All addresses in these descriptors are scratchpad word addresses.

| Opcode | Subtype | Operation | Source and count | Auxiliary | Extra | Table and destination |
| --- | ---: | --- | --- | --- | --- | --- |
| VECTOR_OP (7) | 10 | `scaled_requantize` | INT32 accumulation, count in rows | Q30 scale per row | One positive INT32 activation step | One Q16 word per row |
| VECTOR_OP (7) | 11 | `scaled_quantize` | Q16 input, count in elements | Destination for one activation step | | Packed INT8, up to four values per word, with unused lanes zero |
| VECTOR_OP (7) | 12 | `scaled_rmsnorm` | Q16 input, count in elements | Q16 gain per element | One unsigned Q32 epsilon word | One Q16 word per element |
| VECTOR_OP (7) | 13 | `scaled_rope` | Q16 input, count in elements across complete heads | Q30 cosine for each pair followed by Q30 sine for each pair, reused for each head | | One Q16 word per element |
| VECTOR_OP (7) | 14 | `scaled_residual` | Q16 left operand, count in elements | Q16 right operand | | One Q16 word per element |
| VECTOR_OP (7) | 15 | `scaled_swiglu` | Q16 gate, count in elements | Q16 up projection | 4097-word Q30 exponential table | One Q16 word per element |
| ATTENTION (8) | 16 | `scaled_attention` | One Q16 query head, count in causal positions | Contiguous Q16 key history for the matching head | Contiguous Q16 value history for the matching head | Q30 exponential table at table address, one Q16 head at destination |

The compiler requires initialized scratchpad inputs, and all writes must be disjoint from inputs and each other. The scale-restoration operation rejects negative row scales and nonpositive activation steps. Attention rejects an accessed probability outside the positive Q30 range. Failure suppresses the failing write and returns a completion error. Earlier words may have been written, so the caller must stop inference and discard the failed output.

## Sequence state engine commands (ADR-0014)

These move and address per-sequence state. They do no arithmetic: `SEQ_ATTEND` runs the `scaled_attention` arithmetic above on keys and values streamed from external memory, so its results are bit-identical to subtype 16 over the same history. Bits 7:0 are the opcode and 15:8 the completion tag. Every listed field is unsigned, every unlisted bit must be zero, and a violation fails the command and halts the device.

| Opcode | Fields | Effect |
| --- | --- | --- |
| SEQ_CFG (16) | [23:16] layer, [31:24] field, [95:32] value | Writes one field of a layer's descriptor: 0 key base and 1 value base (byte addresses, 4-byte aligned, below 2^ADDR_BITS); 2 head stride in bytes; 3 geometry: [7:0] KV heads, [15:8] head dim (at most HEAD_DIM, a multiple of the attention lanes), [17:16] mode (0 FULL, 1 WINDOW, 2 STATE), [23:20] format (0 Q16), [28:24] log2 ring slots for WINDOW; 4 capacity (FULL: slots per head; WINDOW: the window, at most the ring; STATE: words per slot). Writing the geometry marks the layer configured. |
| SEQ_ATTEND (17) | [23:16] layer, [31:24] KV head, [47:32] Q16 query, [63:48] Q16 output head, [79:64] exponential table, [103:80] positions so far, [111:104] sequence (0) | Streams the head's keys, then its values, for the last min(positions, window) positions (all of them in FULL mode) into the attention unit. Needs a FULL or WINDOW layer whose head dim equals the attention unit's, positions at most capacity (FULL) and at most SCORE_WORDS after windowing, and an output disjoint from the query and table. |
| SEQ_APPEND (18) | [23:16] layer, [47:24] position, [63:48] keys, [79:64] values, [87:80] sequence (0) | Writes every KV head's key and value at the position (slot position mod ring in WINDOW mode). Keys and values are kv_heads × head_dim consecutive scratch words each. FULL mode needs position < capacity. |

Layout in external memory: entry (head h, slot s) of a layer starts at base + h × head stride + s × head dim × 4, one Q16 word per component, as the staged path's cache. A STATE slot keeps two copies at key base and key base + head stride; one is committed. The top level does not issue STATE operations yet (ADR-0015).

## Decoder lowering and supported shapes

`compile_scaled_decoder` emits AXI loads and stores, existing full-word embedding and greedy selection, the scaled operators, and the existing signed INT8 GEMV. It streams weights and row scales into a reusable local window, quantizes each distinct projection input once, and restores the scale for every row, including logits. Optional token-boundary fabric updates follow the previous token's synchronization command.

The compiler supports batch one, contiguous grouped-query heads of dimension 4, 8, 16, 32, 64 or 128 (attention score scale round(2^30 / sqrt(head dimension)): 536870912, 379625062, 268435456, 189812531, 134217728, 94906266; the RTL's HEAD_DIM parameter selects one), and full adjacent-pair rotary encoding. It requires the specified dense decoder weights. With spec `qk_norm` (Qwen3), each head of q and k is RMS-normalised with the layer's shared `q_norm` / `k_norm` gain before RoPE, using `scaled_rmsnorm` per head (the same integer arithmetic as the reference's `head_norm`). Descriptor and scratchpad capacity also constrain supported models. The external AXI cache is separate for each layer and organized by key/value tensor, KV head, position and component. The lowering stores the current key and value to AXI before reloading the history of their head, then reuses that history for every associated query head. The pinned Stories260K checkpoint compiles through all 512 positions with 56,028 scratch words. Execution at the full context length has not been established.

## Verification

`make test-v2-scaled-decoder` covers the numerical operator boundary tests and full synthetic head4 and head8 programs under AXI backpressure. `make test-v2-scaled-checkpoint CHECKPOINT=...` runs the pinned pretrained checkpoint through the AXI RTL testbench and supports a separate reference fixture for every token. The fixture checks the packed activation, activation step, INT32 accumulator and Q16 result for each projection, all Q16 layer outputs, logits, selected token and every external KV word.

The earlier reference calibration diagnostic, `sim/trace_v2_scales.py`, used three calibration texts and 107 positions. Legacy integer inference agreed with floating-point inference on 1/107 predictions. Scaled integer inference agreed on 106/107 with NLL degradation of −0.1598%. Layer mean absolute errors for legacy execution after fitting an oracle scale were 0.21039, 0.40900, 0.59690, 0.85451 and 1.14170. Scaled-reference errors were 0.00630, 0.01078, 0.01575, 0.02322 and 0.03848. See [the calibration trace](evidence/scaled-integer-development/calibration-trace.json).

## Frozen pretrained acceptance

A fresh 20-story corpus with 2,799 target positions passed the reference and integer quality gates. Integer agreement is 97.249% and NLL degradation is 0.118%. Upstream llama2.c comparison matched all positions within the frozen logit and relative-L2 tolerances. See `evidence/scaled-acceptance/inputs.json`, `stories.txt`, and `results.json` for corpus and checkpoint hashes, frozen thresholds, per-layer errors, greedy rollouts and exact source hashes.

The 11-position compiler-generated RTL tape passed all 122,760 checks under mode3 backpressure while changing compute configurations at token boundaries. An independent mode2 seed run passed as well. This is sampled integrated verification and does not bound all 512 positions or all hardware timing behavior.

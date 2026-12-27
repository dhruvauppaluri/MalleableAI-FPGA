# Scale-preserving integer contract

The opt-in scaled decoder uses signed Q16 activations and residuals, signed INT8 matrix inputs and weights, INT32 dot products, and Q30 per-row weight scales. Offline packing generates constants and tables. Runtime transformer arithmetic uses integers. Existing packed INT8 commands retain their version-1 arithmetic.

## Arithmetic

A Q16 word represents its signed integer value divided by 65536. Offline packing rounds each weight row to INT8 using the row maximum absolute weight divided by 127 and encodes the row scale in Q30. All-zero weight rows have scale zero. Before a matrix operation the activation step is `max(1, ceil(max(abs(x))/127))` in Q16 units. Each activation is divided by the step and packed as signed INT8. Runtime signed division rounds to nearest with ties away from zero. The matrix output is `round(accumulator * row_scale * activation_step / 2^30)` in Q16.

RMSNorm divides the product of the Q16 input and Q16 gain by `max(1, isqrt(floor(sum(x²)/count) + epsilon_q32))`. Residuals add equal-scale Q16 values. RoPE rotates adjacent channel pairs with offline Q30 cosine and sine tables and rounds the result to Q16.

Attention first divides the query–key integer dot product by 65536, then multiplies by the Q30 inverse square root of head dimension and divides by `2^30`. The Q30 scale constants for four- and eight-element heads are 536870912 and 379625062. Stable softmax subtracts each score from the maximum and indexes the Q30 exponential table with `min(4096, round(distance/256))`. Attention divides each probability-weighted sum of values by the sum of probabilities to produce Q16. SwiGLU indexes the same table with the rounded absolute gate value. For negative inputs it uses the complement of the positive Q16 sigmoid. It rounds the gate–sigmoid product and the subsequent product with the up projection separately. Inputs beyond the exponential table range use its final entry.

For the supported shapes, the GEMV input and weight magnitudes are at most 127 and a projection has at most 65535 columns, so each INT32 dot product fits. The maximal magnitude of a legal signed INT32 accumulator times two positive signed INT32 scales is below `2^93`, which fits the 96-bit restoration product. The RMS sum is at most `65535 × 2^62` and its mean plus unsigned epsilon fits in 64 bits. An attention head has at most 256 Q16 inputs and at most 32768 streamed positions. The dot product and numerator for score scaling fit in 96 bits. For P = log2(SCORE_WORDS), use P+31 unsigned bits for the Q30 probability sum and P+63 signed bits for the value sum. Select score_words in the model and matching SCORE_WORDS in hardware from 4096 (default), 8192, 16384 or 32768. Staged attention remains capped at 4096. The wide RoPE and SwiGLU products fit in 96 bits. The reference and RTL check the signed INT32 destination range where a result can exceed it.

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
| SEQ_CFG (16) | [23:16] layer, [31:24] field, [95:32] value | Writes one field of a layer's descriptor: 0 key base and 1 value base (byte addresses, 4-byte aligned, below 2^ADDR_BITS); 2 head stride in bytes; 3 geometry: [7:0] KV heads, {[18], [15:8]} head dim (at most HEAD_DIM, a multiple of the attention lanes), [17:16] mode (0 FULL, 1 WINDOW, 2 STATE), [23:20] format (0 Q16), [28:24] log2 ring slots for WINDOW; 4 capacity (FULL: slots per head; WINDOW: the window, at most the ring; STATE: words per slot). Writing the geometry marks the layer configured. |
| SEQ_ATTEND (17) | [23:16] layer, [31:24] KV head, [47:32] Q16 query, [63:48] Q16 output head, [79:64] exponential table, [103:80] positions so far, [111:104] sequence ID, [114:112] adjacent query count minus one, [119:116] heads minus one (byte cache and sequence 0 only, ADR-0025) | Streams the head's keys, then its values, for the last min(positions, window) positions (all of them in FULL mode) into the attention unit. Needs a FULL or WINDOW layer whose head dim equals the attention unit's, positions at most capacity (FULL) and at most SCORE_WORDS after windowing, and an output disjoint from the query and table. |
| SEQ_APPEND (18) | [23:16] layer, [47:24] position, [63:48] keys, [79:64] values, [87:80] sequence ID | Writes every KV head's key and value at the position (slot position mod ring in WINDOW mode). Keys and values are kv_heads × head_dim consecutive scratch words each. FULL mode needs position < capacity. |

Layout in external memory: entry (head h, slot s) of a layer starts at base + h × head stride + s × head dim × 4, one Q16 word per component, as the staged path's cache. A STATE slot keeps two copies at key base and key base + head stride; one is committed. Whole-slot STATE operations use opcodes 20–23.

### Physical blocks and sequence ownership

| Opcode | Fields | Effect |
| --- | --- | --- |
| SEQ_SEED (25) | [31:16] physical block | Enqueue a distinct physical ID once after reset. |
| SEQ_OPEN (26) | [23:16] sequence ID, [39:24] block count | Reserve a nonempty FIFO prefix for a new sequence. Clear its per-layer published lengths. |
| SEQ_CLOSE (27) | [23:16] sequence ID | Return the reservation to the FIFO in logical order and invalidate the owner. |

The default pool holds 128 IDs, each representing 32 positions in each
head's K and V regions. IDs 1 through 4 identify live sequences. Zero
addresses the contiguous layout only when no sequence is open. The host
sets up all layer descriptors before opening sequences. While any
reservation is live, reconfiguration and contiguous prefetch are rejected.
A host program must keep other layers and DMA writes disjoint from the
pool. The engine checks the K/V extents of the selected layer, address
wrap, and the stride needed for the largest physical ID in a reservation.

For a logical slot s, the physical slot is block_table[s / 32] times
32 plus s modulo 32, with integer division. WINDOW computes its ring
slot before translation. The engine splits the requested interval at
block and ring boundaries, delivering all keys followed by all values.
An append must use the layer's current length. Publication follows the last
successful value response. Attention rejects unpublished positions and
overwritten window prefixes. Allocation and release take one cycle per
block plus control overhead and complete before another command executes.

The compiler's optional `seq_block_order` is the FIFO seed order for a
freshly reset default engine. It opens sequence 1 and closes it before
the last SYNC. The order must cover the entire prefill and feedback or
the layer's power-of-two ring, whichever applies. Sparse physical IDs
require backing space through the maximum ID. Reusing a live pool across
programs requires omitting already seeded IDs.

## Decoder lowering and supported shapes

`compile_scaled_decoder` emits AXI loads and stores, existing full-word embedding and greedy selection, the scaled operators, and the existing signed INT8 GEMV. It streams weights and row scales into a reusable local window, quantizes each distinct projection input once, and restores the scale for every row, including logits. Optional token-boundary fabric updates follow the previous token's synchronization command.

The compiler supports batch one, contiguous grouped-query heads of dimension 4, 8, 16, 32, 64, 128 or 256 (attention score scale round(2^30 / sqrt(head dimension)): 536870912, 379625062, 268435456, 189812531, 134217728, 94906266, 67108864; the RTL's HEAD_DIM parameter selects one), and full adjacent-pair rotary encoding. It requires the specified dense decoder weights. With spec `qk_norm` (Qwen3), each head of q and k is RMS-normalised with the layer's shared `q_norm` / `k_norm` gain before RoPE, using `scaled_rmsnorm` per head (the same integer arithmetic as the reference's `head_norm`). Descriptor and scratchpad capacity also constrain supported models. The external AXI cache is separate for each layer and organized by key/value tensor, KV head, position and component. The staged path loads history once per KV head. The sequence engine streams one history per group of up to eight queries within a KV head. The pinned Stories260K checkpoint compiles through all 512 positions with 56,028 scratch words. Execution at the full context length has not been established.

## Wider attention and vocabulary tiles

The Q projection has `n_heads × head_dim` rows. The O projection consumes
that many columns. Both residual paths use `d_model`. With
`rope_layout=half_split`, packing interleaves the first and second halves
of each Q/K head, including the per-head gain. V and O retain checkpoint
order. The default layout is adjacent. A tied checkpoint can omit
`lm_head.weight`. An explicit tied head must equal the embedding.
By default gather uses a Q16 image while the streamed head uses INT8 rows and Q30 scales.

DMA_GATHER uses bits 127:96 for the exclusive row bound. The index comes
from a full scratch word. The compiler checks the whole table fits the
32-bit byte address space, and hardware checks the selected row.

ARGMAX (VECTOR_OP subtype 1) uses bits 103:72 for a zero-based row offset
and bits 105:104 for one of four independent reductions. Bits 127:106
must be zero. Offset zero starts a reduction. Subsequent offsets must
equal the previous offset plus the previous row count in that slot.
Every command writes a 32-bit winning index. Strict signed comparison
retains the earliest equal maximum across tiles. Legacy commands clear
both fields and reduce a single tile. Reset clears all continuation state.

Fused head tiles start on a scale group boundary. Each tile writes
its logits to the matching range in the token's contiguous external
observation. The final tile may be short. The compiler reuses scratch
between attention, MLP and head phases after each phase's last read.
The external image is a read-only word view above the small-image threshold.

## Verification

`make test-v2-scaled-decoder` covers the numerical operator boundary tests and full synthetic head4 and head8 programs under AXI backpressure. `make test-v2-scaled-checkpoint CHECKPOINT=...` runs the pinned pretrained checkpoint through the AXI RTL testbench and supports a separate reference fixture for every token. The fixture checks the packed activation, activation step, INT32 accumulator and Q16 result for each projection, all Q16 layer outputs, logits, selected token and every external KV word.

The earlier reference calibration diagnostic, `sim/trace_v2_scales.py`, used three calibration texts and 107 positions. Legacy integer inference agreed with floating-point inference on 1/107 predictions. Scaled integer inference agreed on 106/107 with NLL degradation of −0.1598%. Layer mean absolute errors for legacy execution after fitting an oracle scale were 0.21039, 0.40900, 0.59690, 0.85451 and 1.14170. Scaled-reference errors were 0.00630, 0.01078, 0.01575, 0.02322 and 0.03848. See [the calibration trace](evidence/scaled-integer-development/calibration-trace.json).

## Frozen pretrained acceptance

A fresh 20-story corpus with 2,799 target positions passed the reference and integer quality gates. Integer agreement is 97.249% and NLL degradation is 0.118%. Upstream llama2.c comparison matched all positions within the frozen logit and relative-L2 tolerances. See `evidence/scaled-acceptance/inputs.json`, `stories.txt`, and `results.json` for corpus and checkpoint hashes, frozen thresholds, per-layer errors, greedy rollouts and exact source hashes.

The 11-position compiler-generated RTL tape passed all 122,760 checks under mode3 backpressure while changing compute configurations at token boundaries. An independent mode2 seed run passed as well. This is sampled integrated verification and does not bound all 512 positions or all hardware timing behavior.

## Optional residual projection correction

For a dense decoder block with `residual_projection` enabled, pack W0 by
the existing per-row rule. Pack W1 independently from W minus the decoded
W0 (including its stored Q30 scale). Use the standard activation quantizer
for X0. VECTOR_OP subtype 17 takes source, destination and count. All other
fields are zero. It writes one signed Q16 remainder per element, x minus
the signed packed byte times the activation step, computed with a wide
product before subtraction. Apply the same activation quantizer to this
remainder to obtain X1. Compute three ordinary restored Q16 GEMVs and
two checked Q16 residual additions in the order (W0 X0 + W1 X0) + W0 X1.
Omit the second-order W1 X1 term. Every dot uses signed INT8 operands,
INT32 accumulation and its own ADR-0012 restoration. The vocabulary head,
cache and nonlinearities retain the original contract. No runtime floats.
The baseline remains selectable without the flag.

## Shared GQA stream

SEQ_ATTEND [114:112] encodes one less than the number of adjacent queries
sharing this KV head (1 through 8). Higher bits are zero. The query and
output regions each span that many contiguous heads. Existing scalar and
paired encodings are unchanged. The engine holds each K or V vector until
all active pairs consume it. Each query has independent score, maximum,
probability mass and weighted output state.

SEQ_ATTEND [119:116] encodes one less than the number of KV heads served by one
command (ADR-0025). Head h + i reads its queries i q d words after the first
head's (q queries of d words), its key and value shifts i d / 4 words after, and
writes i q d words after. Results equal those of single commands. More than one
head needs the byte cache with entries of whole bus beats, and sequence 0;
anything else fails the command.

The compiler uses ceil(G / 8) history streams and never crosses a KV
group boundary. Unused lanes in the final pair are ignored. Registered
even and odd score banks each hold four heads. Exponential lookup and
output division are serialized across active queries.

## Optional local/global and GeGLU parameters

Each layer may select a finite positive RoPE base. The position, Q30
encoding and full-head pair rotation are unchanged. Fold a supplied RMS
gain offset into each RMS gain before rounding, and an embedding scale
into the input gather image only, leaving tied output weights unscaled.

For tanh GeGLU, use the existing subtype 15 datapath and a separate
4,097-word table. For index i, let x = i / 256. Store the nearest-even
Q30 integer for exp(−2 sqrt(2/π) (x + 0.044715 x³)). The gated path
rounds abs(gate) to the nearest bin, ties up, clamps at 4096 and uses the
existing signed sigmoid complement, Q16 gate multiplication and Q16 up
multiplication. This implements the tanh approximation through the sigmoid
identity. Zero is a valid entry at the saturated end. Attention always
retains its original exponential table. No model is promoted by this option.

### Partial rotary prefix

For each head require an even, positive integer R = head_dim ×
partial_rotary_factor ≤ head_dim. Interleave only the first R rows of a
half-split projection and its corresponding RMS gains. Frequency pair i
uses theta^(-2i/R) within this prefix. Supply Q30 (1, 0) coefficients for
each remaining pair so the existing multiply and shift return the input
exactly. The default factor is one. Dynamic frequency scaling stays disabled.

### Lossless tied lookup

When compact_tied is enabled, retain the fused INT8 head and its scale
beats. Store a separate correction record per token consisting of a
nonnegative signed 32-bit multiplier M and one signed byte per component.
Choose M by rounding the Q30 head step to Q16 and require every difference
between the original Q16 embedding and M times the signed head byte to fit
in INT8. Reject any violation. This is lossless and requires no new
calibration. Width must be a whole number of stream beats.

Opcode 19 (HEAD_GATHER) has the DMA_GATHER layout. Count is packed words.
Skip one scale beat per group of STREAM_BYTES/4 rows, including the
current group's header. VECTOR_OP 18 (restore_embedding) consumes packed
signed bytes at source and auxiliary, little endian, plus M at extra.
Count is components, a multiple of four. Write signed Q16 words using
source × M + auxiliary with checked INT32 range and no rounding.

Scaled residual may replace its first operand at precisely the same base.
Partial overlap and overlap with the second operand remain invalid.

### Shared divisor experiment

For unsigned W-bit n after the operation's prescribed rounding bias and
positive divisor d, precompute r = floor(2^W/d) in W+1 bits. The estimate
a = floor(n × r / 2^W) satisfies a ≤ floor(n/d) ≤ a+1 since the error
before truncation is less than n/2^W for n > 0 and zero at n = 0.
Increment exactly when n − a × d ≥ d. Check overflow after correction.
All products are full width. The standalone experiment shares a reciprocal
across lanes and keeps signed restoration outside the unit. Use a distinct
reciprocal for every changing divisor, including every sigmoid table bin.

### STATE slot transport

SEQ_READ (20) and SEQ_WRITE (21) encode layer in [23:16], scratch word
address in [39:24] and exact slot length in words in [55:40]. SEQ_COMMIT
(22) and SEQ_ROLLBACK (23) take only a layer. All unused bits must be
zero. These commands apply only to the current single-sequence STATE
descriptor. Configure key base, byte stride, geometry and capacity before
use. Both copies must fit in the external address space. Each whole slot
must fit scratch and be divisible by the attention lane count. Reads see
the committed copy until COMMIT publishes a successful write. ROLLBACK
discards a shadow. Either operation without a pending write is a no-op.
The caller initializes the committed copy before first read. Transport
is word-exact and makes no choice of mixer arithmetic.

### Sequence key prefetch

SEQ_PREFETCH (24) takes a FULL layer in [23:16] and a whole beat count
1–8 in [31:24]. Bits [39:32] select a sequence. Zero uses contiguous
storage. A nonzero ID must be open and the hint must fit both the first
logical block and the committed length. Drafts do not count. Dispatch
translates block zero and tags the buffer by physical address. Page
operations invalidate the buffer. Other payload bits must be zero. The layer must have an
aligned key base and room for the requested prefix of KV head zero. Only
prefetch already initialized words. The reader runs as a noncritical
master while independent streamed projections proceed. Its tagged
completion reports read faults. On the next matching attention request
with more than the buffered words, supply the prefix from the buffer and
fetch the remaining beats from memory. Reconfiguration, an overlapping
write or a subsequent hint invalidates the entry. Correctness never
depends on a hit.

## Exact variable-divisor pipeline

Packing, RMS scaling, SwiGLU and attention output use reciprocal_pipe.
For positive denominator d with b significant bits, normalize D = d / 2^b.
The table index k = floor(512 D) selects a seed rounded down from
512 / (k+1) with F = quotient width + 4 fractional bits. Consequently
0 < x <= 1/D and x < 2. The seed depends only on the divisor.

Each iteration computes x' = floor_F(x (2 - ceil_F(D x))). Here floor_F
and ceil_F round to multiples of 2^-F. The upward rounding of D x and
downward rounding of the final product keep x' below the exact inverse.
In exact arithmetic the new relative error is (1 - D x)^2. The two
roundings increase that bound by at most (D x + D) 2^-F, conservatively
bounded by 3 times 2^-F. The factor 2 - ceil_F(D x) is represented by
two's complement negation in F+1 bits. This is valid because 0 < D x <= 1.

The rational bound test checks all 256 seed buckets for each quotient
width from 7 to 33. After zero iterations for 7 bits, two through 17 bits,
or three above 17 bits, the relative error times 2^QB is below one.
For any nonoverflowing numerator n, floor(n x / 2^b) is therefore exact
or one low. Increment it exactly when n minus the estimated quotient
times d is at least d. The independent comparison (n >> QB) >= d detects
overflow before quotient truncation. Signed rounding bias and signs remain
in the caller. A zero denominator is outside the divider contract.

## Vector retirement

RMS scaling, quantization, residual quantization and attention output share
a divisor within each group of VECTOR_LANES components. Quantization packs
four signed bytes per scratch word, retaining partial words for one or two
lanes and zeroing bytes outside the final group. In wider configurations
packed groups use the largest whole multiple of four lanes available.
SwiGLU and GeGLU use one independent coefficient lookup and sigmoid
division per lane. RoPE rotates adjacent pairs within the current head
and retains a scalar path for configurations without a full pair.

The scratchpad provides three registered read ports per lane for these
operations. Each operation commits consecutive destination words in order.
In the event of a failing element in RMS, RoPE or SwiGLU, the valid earlier
lanes are written, the failing and later lanes are masked and in-flight
valid bits are flushed. An inactive tail lane cannot trigger a fault.

## Paged speculative history

SEQ_APPEND bit 88 stages a draft for a nonzero sequence. Position must equal
the committed length plus the owner's pending count. Each layer can hold one
owner's draft of up to eight positions, each at most 1,024 words per K or V
across all heads by default. The owner sees the combined history through
SEQ_ATTEND. Other owners can advance committed histories independently.
An unresolved owner cannot close or append directly to that layer.

SEQ_COMMIT (22) and SEQ_ROLLBACK (23) select layer [23:16] and sequence
[31:24]. Higher bits must be zero. Sequence zero selects the existing STATE
operation. A nonzero sequence must own a nonempty tail. Rollback discards
all drafts without an AXI write. Commit writes them in order and publishes
length after the final successful response. A failed commit can leave
partially overwritten pages. Rebuild affected history before resuming.

## Shared committed histories

SEQ_COPY (28) selects layer [23:16], source sequence [31:24], destination
sequence [39:32] and prefix length [63:40]. Higher bits are zero. Both
IDs must be open, distinct, nonzero and sized for the layer. The destination
layer must be empty. The source must own its history directly. Neither
endpoint can have a pending draft on this layer. FULL accepts a nonempty
committed prefix. WINDOW copies the current committed length so every
retained position is available. The child appends into its own reservation.
Closing a parent is illegal until its children close. A WINDOW parent is
read-only while shared, protecting physical ring entries from overwrite.

## Direct STATE snapshot

For SEQ_COPY with [31:24] zero, [23:16] is the source STATE layer and
[39:32] the destination STATE layer. All higher bits are zero. The slots
must be distinct, disjoint and equally sized. A dirty destination must be
resolved first. Copy the committed source into the destination shadow.
Publish by toggling the destination only after the final successful write.
A bus failure leaves both committed slots unchanged.

## Sequence migration

SEQ_SPILL (29) and SEQ_RESTORE (30) use layer [23:16], sequence [31:24],
absolute committed length [55:32] and DDR byte pointer [92:56]. Higher
bits are zero. Use a 37-bit address map with HBM below 16 GiB and DDR
in [16 GiB, 80 GiB). The host owns disjoint, beat-aligned image extents
and reuses the same geometry and length when restoring. Each KV head
entry occupies whole beats. The packed image contains the most recent
min(length, ring size) positions for WINDOW or all positions for FULL,
oldest first, with K then V per ascending head. A spill copies a committed
history without closing it. Close only after all layer spills succeed.
Restore into an empty reservation. It publishes the length only after
all responses succeed. A failed image must be discarded. An interrupted
restore leaves the destination unpublished and may be retried in full.

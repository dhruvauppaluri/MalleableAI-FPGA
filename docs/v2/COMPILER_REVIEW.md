# Compiler review

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Checkpoint acceptance update — 2026-11-29

The fractional-weight packing fix is committed and nonzero RTL tests pass. Current pretrained integer quality fails; see NUMERICAL_VALIDATION.md. The 36-case corrected synthetic memory study is recorded in PERFORMANCE_EXPERIMENTS.md. No AWS F2 timing, board throughput or checkpoint deployment acceptance is claimed. Learned scheduling remains deferred until numerical correctness and representative execution are established.


The frontend constructs a common decoder graph from model metadata. Family
selection alone does not establish a variant's operator compatibility.
The host execution path has its own implementation. Head-count validation now
checks types and positive dimensions before divisibility.

The original residual/norm fusion disconnected the input to the second
residual operation. A dataflow regression reproduced the missing producer.
Residual/norm and QKV/RoPE fusion now preserve intermediates with consumers
outside the fused pair. A graph label does not establish physical reuse or
lower memory traffic. Require differential execution and traffic counters
before claiming fusion gains.

The logical scheduler emits estimated-size prefetches near their consumers.
It does not model actual bank sizes, address lifetimes, or DMA completion.
Hardware v1 is available through `compiler.codegen.emit_hardware_v1`. The
function consumes explicit descriptors, emits 128-bit words, and rejects
unsupported operators, out-of-capacity regions, uninitialized reads, and
GEMV input/output aliasing. `make test-v2-axi` encodes the fixture directly
from those descriptors. The hardware lowering covers the batch-one decoder graph's vocabulary
projection and optional greedy selection. Explicit requantization
descriptors connect INT32 projection outputs to a subsequent packed INT8
GEMV. The separate `compile_decoder` lowering now emits
a full batch-one packed INT8 program for a four-element-head GQA decoder.
It owns the tensor layout, scratch validity, causal cache ranges and
greedy feedback schedule. The generic logical scheduler still cannot
encode arbitrary checkpoint architectures in this hardware ISA. The encoded prefetch has a concrete address, count and
lifetime, while the default logical compiler still uses estimated sizes.

The current cost model infers GEMM and GEMV work from a defaultable scalar
dimension, rather than the actual output, inner, and batch dimensions. It
models overlap without cycle-level contention or completion dependencies.
Use concrete tensor dimensions, transaction shapes, bank dependencies and
measured stall counters to establish the deterministic baseline. Evaluate
linear and temporal policies against that baseline on independent traces.

The deterministic decoder can stream weights, alternate two staging
regions and prefetch, or preload resident matrices. These schedules use
the same tensors and integer equations. The measured build skips
vocabulary work before the final prompt position. A diagnostic build
keeps those intermediate logits for differential testing.

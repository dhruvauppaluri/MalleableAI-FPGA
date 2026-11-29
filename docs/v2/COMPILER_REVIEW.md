# Compiler review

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
GEMV. The remaining graph has no
hardware lowering. The encoded prefetch has a concrete address, count and
lifetime, while the default logical compiler still uses estimated sizes.

The current cost model infers GEMM and GEMV work from a defaultable scalar
dimension, rather than the actual output, inner, and batch dimensions. It
models overlap without cycle-level contention or completion dependencies.
Use concrete tensor dimensions, transaction shapes, bank dependencies and
measured stall counters to establish the deterministic baseline. Evaluate
linear and temporal policies against that baseline on independent traces.

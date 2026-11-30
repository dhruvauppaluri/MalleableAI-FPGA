# PR #13 critical audit

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Checkpoint gate correction — 2026-11-29

**P0 confirmed, fixed in f8b591b:** `malleable/llm/fabric_execute.py:11`, `_as_rows`, converted fractional matrix weights with `int()` before quantization. Random fixture weights in [-0.05, 0.05] became zero. Prior synthetic differential passes established agreement on degenerate data, not meaningful transformer arithmetic. Expected: preserve fractional values until quantization. Actual: zero matrix weights and logits. Reproduction: `python3 -m unittest tests.test_fabric_decode.FabricDecodeTests.test_fractional_checkpoint_weights_survive_packing` fails before the fix and passes after changing conversion to float. Confidence high. Performance relevance: earlier cycle counts cannot establish quality-equivalent inference. All RTL tests were rerun after correction, including 1,448-word default/reconfiguration and 2,632-word head-8 comparisons.

**P0 confirmed, unresolved:** the fixed V2 integer contract fails pretrained Stories260K quality, with 0/244 next-token agreement and perplexity 335.62 against 9.73. See NUMERICAL_VALIDATION.md for pinned artifacts and reproduction. Likely cause: lost scale relationships across matrix/vector/residual operations; scale-aware host diagnostics support this hypothesis but do not prove a single root cause. Required correction: explicitly designed per-row weight and activation scale propagation, differential intermediate checks and fresh checkpoint acceptance. Performance relevance critical: existing performance cannot be advertised at acceptable checkpoint quality. Confidence high in failure, medium in complete root cause.


The base and merge base are `d5069b35ba9790c08e7fdf776336c1de4fa9ec76`.
The pinned head is `0b8fab558e59460b674a337f8c72d2690321cc2c`. The PR is
open and the GitHub discussion and review queries were empty. The local Git
comparison recovered 212 changed files with 5,636 additions and 33,209
deletions. Commit order is `5ea4084`, `090e1d1`, `cd60f2c`, `523b24e`,
`a46a9fe`, `94267fd`, and `0b8fab5`. Most deleted lines are from the
retired OpenTPU tree. Historical evidence remains under `docs/evidence`.
[PR #13](https://github.com/dhruvauppaluri/MalleableAI-FPGA/pull/13)

| Finding | Evidence and reproduction | Expected and actual behavior | Cause, correction, and verification | Performance relevance and confidence |
| --- | --- | --- | --- | --- |
| P0 • Transformer execution gap | Follow `malleable/llm/runtime.py:54–86`, `compiler/codegen.py:4–15`, and the dense top ports | A hardware schedule must retire RTL commands. Runtime instead executes Python token steps and emits schedule records. | There is no executable transformer lowering. A separate hardware encoder and AXI vocabulary projection with greedy selection now pass `make test-v2-axi`. Finish the operator path with full logits and KV differential tests. | Blocks end-to-end measurement. Confirmed. |
| P0 • External memory gap | Inspect `rtl/malleable_accelerator_top.sv:29–70` and `Makefile:8–13` at the PR head | Transformer loads and stores need a memory master. The PR top only exposes a programming port and readback. | DMA modules were modeled separately. The new slice demonstrates AXI-backed range ownership, tagged prefetch and measured overlap. Physical memory banking remains open. | Blocks inference memory analysis. Confirmed. |
| P1 • Profile/RTL configuration mismatch | Call `kind7_word(profile(name))` for all four names in `compiler/fabric.py`. Inspect `rtl/controller/fabric_config.sv:36–41` and dense accumulator instantiation. | Named capacities should map to independent physical columns. All four profiles are logically legal and fail encoding. The dense top has one accumulator. | Logical maxima describe a future datapath. The separate AXI slice now validates enable masks and independent results at 1, 2, 4 and 8 columns. The legacy top and logical profiles remain distinct. | Potentially large in compute-bound cases. Confirmed. |
| P1 • Rejected idle configuration damages active state | Add a committed-lane check after the invalid reserved-bit write in `sim/malleable_runtime_config_tb.sv`. At PR head the check fails at cycle 184. | The request should report an error and preserve prior state. The PR head clears lanes and pending state. | Lane zero served as a start interlock. The fix gives that interlock separate state. Both the new regression and existing invalid-start and numerical checks pass. | Correctness and availability impact. Confirmed. |
| P1 • Residual fusion drops a live tensor | Walk inputs and outputs of `fuse_residual_norm(from_transformer_spec(spec))`; `L0_r2+rms_norm` consumes missing `L0_r1`. | The residual tensor must remain available to the second residual operation. The original fusion loses its producer. | Adjacency-based replacement omitted live intermediates. Both fusion passes now preserve intermediates used elsewhere. The focused graph and schedule tests pass. | Blocks executable fused lowering. Confirmed. |
| P2 • Softmax approximation error | Replay `tests.test_v2_phase2.LutSoftmaxGapTests` and inspect individual gap metrics. | Floating-point comparison should quantify effects at useful score scaling. Seeded max INT8 error is 8, 6, and 9 at contexts 64, 128, and 256. | The shift LUT drops or coarsens probability mass. Quantify layer and generation effects before changing semantics. | Accuracy gate for performance comparisons. Operator discrepancy confirmed. |
| P2 • Learned cost model evaluation is in sample | Inspect `optimizer/tape_fit.py:34–56`. | A learned scheduler should beat the strongest deterministic comparator on independent workloads. Tape fit computes MAE on the rows used to fit and compares to a mean. | Missing independent split and policy replay. Re-evaluate on integrated traces after correctness and telemetry pass. | Scheduling gain unknown. Evaluation weakness confirmed. |

Compiler, memory, physical implementation, and numerical follow-up are
tracked in the companion reports. The complete hardware audit and benchmark
campaign remain open.

At the PR head, signed division in the RTL RMSNorm and attention slices
also disagreed with the host integer contract. This P1 mismatch affects
negative fractional results and is confirmed by focused regressions. It
blocks bit-exact complete RTL execution until slices agree with the host.
The repaired kernels floor signed quotients and preserve high bits during
attention rescaling. See [numerical validation](NUMERICAL_VALIDATION.md).

The P0 execution and AXI gaps are now closed for the supported synthetic
batch-one shape. A single compiler program runs two actual causal GQA
layers, accesses parameters via AXI and feeds the hardware-selected token
back into decode. Diagnostic and runtime configuration stress runs both
match all 1,448 reference words. Checkpoint-scale, board and physical
storage limits remain distinct from this confirmed result.

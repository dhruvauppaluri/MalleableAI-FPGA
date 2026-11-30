# V2 design decisions

## Scale-preserving implementation progress

The new integer-only reference reaches 106/107 next-token agreement on calibration data. Compiler and RTL subtype 10 restore per-row scales with checked Q16 outputs, verified through AXI under backpressure. The existing RTL suite passes. Full checkpoint hardware quality remains open while the other Q16 vector operations and decoder lowering are implemented. See [the explicit contract and remaining work](SCALED_INTEGER_CONTRACT.md) and [calibration trace](evidence/scaled-integer-development/calibration-trace.json).


## 2026-11-29 — checkpoint quality gate

Preserve current dense INT8/INT32 compatibility semantics; do not silently substitute a passing floating-vector diagnostic. Require an explicit scale-propagation design and implementation before declaring pretrained quality closed. Keep AWS F2 deployment/measurement separate from simulation acceptance. No SSM deployment is justified by the present failed quality gate.


| ID | Decision | Why | Revisit when |
| --- | --- | --- | --- |
| D1 | Freeze V1 as tag `v1-four-personality-baseline` | Preserve four-personality evidence | Never rewrite the tag |
| D2 | Do not vendor or depend on the Qwen accelerator repo | Project separation | Never |
| D3 | Dense INT8/INT32 is the execution numeric contract | OpenTPU retired ADR-0011 | New ADR if a format is added |
| D4 | Unified fabric is the Malleable dense/compiler stack | User: remove OpenTPU | Do not re-vendor OpenTPU |
| D5 | Pending register; commit at layer boundary only | Mid-tile stride change would corrupt reductions | Tile-boundary commits only with a new test |
| D6 | Operand-isolate unused lanes (zeros), no extra clocks | FPGA-safe; prompt forbids fabric-generated clocks | Clock enables after synthesis data |
| D7 | Kind 7 reserved bits must be zero | Prevent silent forward-incompatible encodings | ADR when adding columns/tile/precision |
| D8 | Treat AXI-stress ~80% cycle hit as the primary LLM bottleneck | Published 2026-10-03 tapes | After Phase 2 measurements |
| D9 | Analytical / existing legal selector is the scheduler baseline | Prompt: deterministic scheduler before learned | After a measured cost model exists |
| D10 | Do not use an LLM as the hardware scheduler | Overhead | Unlikely |
| D11 | Compiler default is analytical + LUT; linear model optional | Plan: deterministic baseline first | After measured RTL labels beat LUT |
| D12 | V1 personality `config()` unchanged | Frozen quality/benchmark IDs | Only with a new identity ADR |
| D13 | Kind-7 tile_log2 actually changes tile width | Real scheduling knob | After DMA tiles exist |
| D14 | OpenTPU runtime MXU masks | Superseded by ADR-0011 (OpenTPU removed) | Do not restore OpenTPU |
| D15 | LUT scheduler stays default even if a linear tape fit beats a mean predictor | Plan: deterministic baseline first; fit is optional | After measured RTL labels on a new authorized tape |
| D16 | Speculative decode stays off while tapes are memory-bound | Phase 9: only if bottlenecks say so | If compute-bound evidence appears |
| D17 | Version the executable AXI command path independently of logical schedules | Preserve host callers and reject unsupported hardware operations | When integrated graph lowering needs more opcodes |
| D18 | Enable prefix column and lane masks in the AXI GEMV engine | Verify independent reductions under one physical implementation | When mapped banking or GEMM requires remapping |
| D19 | Prefetch owns a scratch range until AXI completion | Permit concurrent disjoint GEMV and prevent incomplete-data consumption | When explicit physical banking is added |

| D20 | Keep first end-to-end target within packed INT8 batch-one GQA | Exercise actual execution, AXI and autoregressive feedback before checkpoint scaling | After wider heads and mapped memory |
| D21 | Prefer measured weight residency where scratch capacity permits | Remove repeated external weight traffic | When workload sizes and memory layout change |
| D22 | Keep the deterministic scheduler as the default | Fixed eight columns equals the Q10 SSM replay at 97,801 cycles | If real telemetry exposes a decision with a net gain |

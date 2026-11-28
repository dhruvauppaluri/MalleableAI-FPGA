# V2 design decisions

| ID | Decision | Why | Revisit when |
| --- | --- | --- | --- |
| D1 | Freeze V1 as tag `v1-four-personality-baseline` | Preserve four-personality evidence | Never rewrite the tag |
| D2 | Do not vendor or depend on the Qwen accelerator repo | Project separation | Never |
| D3 | Keep dense INT8/INT32 contract and OpenTPU boundary separate | Two numeric worlds already exist | New ADR if a shared format is required |
| D4 | Start unified fabric on the dense top, not by forking OpenTPU MXU | Smallest legal-boundary control path we own | After Phase 1 dense tests, attempt MXU masks |
| D5 | Pending register; commit at layer boundary only | Mid-tile stride change would corrupt reductions | Tile-boundary commits only with a new test |
| D6 | Operand-isolate unused lanes (zeros), no extra clocks | FPGA-safe; prompt forbids fabric-generated clocks | Clock enables after synthesis data |
| D7 | Kind 7 reserved bits must be zero | Prevent silent forward-incompatible encodings | ADR when adding columns/tile/precision |
| D8 | Treat AXI-stress ~80% cycle hit as the primary LLM bottleneck | Published 2026-10-03 tapes | After Phase 2 measurements |
| D9 | Analytical / existing legal selector is the scheduler baseline | Prompt: deterministic scheduler before learned | After a measured cost model exists |
| D10 | Do not use an LLM as the hardware scheduler | Overhead | Unlikely |
| D11 | Compiler default is analytical + LUT; linear model optional | Plan: deterministic baseline first | After measured RTL labels beat LUT |
| D12 | V1 personality `config()` unchanged | Frozen quality/benchmark IDs | Only with a new identity ADR |
| D13 | Kind-7 tile_log2 actually changes tile width | Real scheduling knob | After DMA tiles exist |
| D14 | OpenTPU runtime MXU masks are illegal on pinned RTL | Parameters + ConfigMismatch + frozen traces | Only with new OpenTPU RTL and a new identity ADR |
| D15 | LUT scheduler stays default even if a linear tape fit beats a mean predictor | Plan: deterministic baseline first; fit is optional | After measured RTL labels on a new authorized tape |
| D16 | Speculative decode stays off while tapes are memory-bound | Phase 9: only if bottlenecks say so | If compute-bound evidence appears |

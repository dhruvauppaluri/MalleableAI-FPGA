# Full numerical and integration correction plan

The acceptance target is a pinned pretrained transformer executed through the AXI RTL path with a documented integer contract, reproducible quality gates and measured simulation performance. Physical F2 measurements follow the user's deployment. Astra coordinates integration, Sol owns RTL, compiler and independent quality validation, and Luna audits edge cases and deployment requirements.

| Workstream | Required correction | Acceptance evidence |
| --- | --- | --- |
| Reference and bounds | Validate supported shapes and finite weights, define rounding/scales, use wide intermediates, reject overflow, roll back failed tokens | Regression tests, operator traces, documented contract |
| Vector RTL | Dynamic INT8 packing, Q16 RMSNorm, RoPE, residual, SwiGLU and scaled attention | Differential edge cases and integrated operator execution |
| Compiler and memory | Lower complete scale-aware inference, propagate metadata, preserve KV across layers/tokens, validate disjoint regions and capacities | Compiler legality tests and full checkpoint fixture |
| Quality | Freeze fresh corpus before evaluation, validate floating reference independently, compare logits/layers/tokens/NLL/generation | >=1,024 positions, >=90% next-token agreement, <=5% NLL degradation |
| Integrated verification | AXI stress, completion/errors, configuration boundaries, KV and intermediates | Multi-layer, multi-token differential checks under reproducible pressure |
| Performance and synthesis | Measure corrected path and overhead, check synthesizability and resource implications | Cycle/traffic logs, synthesis provenance, no assumed clock |
| F2 preparation | Identify shell, memory controller, banking, host transport and timing requirements | Concrete deployment blocker checklist and available-tool results |

Work proceeds by dependency. Quality acceptance waits for a frozen reference. A failed acceptance split is retained and never used to tune a subsequent candidate. Compiler and hardware integration are tested against the same explicit contract. Passing unit tests alone does not close the integrated or numerical gates.

Current inherited defects include lost tensor scales, unimplemented Q16 vector RTL, insufficient acceptance coverage, implicit overflow in NumPy intermediates, missing input validation, and partially mutated KV state after failures. The wider Q16 representation also increases traffic and resource demand. Each fix is tracked in source, tests and the final evidence manifest. Physical F2 readiness requires platform work beyond the numerical correction and remains a distinct measured milestone.

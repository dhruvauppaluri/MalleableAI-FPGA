# Hardware readiness

See the [local plan audit](LOCAL_PLAN_AUDIT.md) for current evidence and open hardware gates.

## Scale-preserving acceptance — 2026-11-30

Fresh 20-story Stories260K acceptance passes on 2,799 target positions with 97.249% next-token agreement and 0.1178% NLL degradation. Pinned upstream llama2.c matched the floating reference on all 2,799 positions. The full metrics and corpus hashes are archived in evidence/scaled-acceptance/results.json. Five of twenty 16-token greedy continuations diverged before token 16. This distinction is recorded in the per-sequence results.

The compiled five-layer decoder passed 122,760 checks over three prompt and eight generated positions with 8/4/2/8 column configurations under deterministic AXI backpressure. An independent seed/stall run passed. Four- and eight-element synthetic head paths pass RTL tests. A short actual RTL prompt generated tokens from the simulator memory dump through tools/run_scaled_checkpoint.py.

The eight-column simulation study measured 700,623 cycles nominal and 1,873,242 cycles under mode-3 memory pressure across the three prompt and four subsequent positions. No clock is assumed. This is not an F2 rate. Test lint, Yosys structural synthesis, RTL regressions and bounded DMA proof passed. Full host discovery was terminated after hanging at startup of the existing Starlette TestClient event-stream test in the supplied AnyIO environment. Focused tests for the changed reference/compiler pass. No vendor place-and-route, F2 transport or physical measurement exists.


## Checkpoint acceptance update — 2026-11-29

The fractional-weight packing fix is committed and nonzero RTL tests pass. The legacy per-tensor pretrained path failed quality; see NUMERICAL_VALIDATION.md. The 36-case corrected synthetic memory study is recorded in PERFORMANCE_EXPERIMENTS.md. No AWS F2 timing, board throughput or checkpoint deployment acceptance is claimed. Learned scheduling remains deferred until numerical correctness and representative execution are established.


The repository's Quartus projects target Cyclone V `5CSEMA5F31C6` with
virtual pins for individual dense kernels. There is no board wrapper or
timing-closed integrated V2 design. The full batch-one decoder elaborates and passes
Icarus Verilog 12.0 simulation. Quartus and the target board are unavailable.

The v1 scratchpad has multiple combinational reads and variable byte
selection. Resource scaling and efficient block RAM inference are open.
Budget memory ports and bank weights across active matrix columns before
increasing compute width. After preliminary synthesis, require a board
wrapper, actual memory controller and host interface, clocks and
constraints, post-fit resource use, timing reports, and board validation
before reporting physical token rates.

Run `make synth-v2-axi` with Yosys 0.52 to check the integrated hierarchy
and collect generic RTLIL cell counts at the default scratch capacity of
256 words.

| Matrix columns | Lanes | Generic cells | Generic multipliers | Collected memories |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 1204 | 50 | 5 |
| 1 | 16 | 1384 | 62 | 5 |
| 2 | 16 | 1543 | 78 | 5 |
| 4 | 16 | 1856 | 111 | 5 |
| 8 | 16 | 2483 | 178 | 5 |

These counts precede technology mapping and carry no DSP, LUT, BRAM, or
Fmax claim. The 8 × 16 design needs an explicit port/banking plan before
drawing conclusions about target resource use.

At 2,048 words, the 8-column, 16-lane scratch elaborates to one generic
memory with 50 read ports and 12 write ports. Packed-word sharing reduces
the operand reader count to at most five reads per column tile, including
unaligned lane settings. This is still a physical mapping blocker.
Use a registered, mapped banking design and verify port arbitration
before estimating BRAM or attempting timing closure. Without Quartus,
the target board, and a device-side host transport, the repository has no
measured physical clock or tokens/s.

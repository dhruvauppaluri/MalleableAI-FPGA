# 39 · Stage 2: F2 shell, host bridges and card driver

The design decisions are in [ADR-0017](../../adr/0017-f2-shell-and-host-interface.md). The
checks below are simulation. It has since [run Qwen3-0.6B on the
card](../evidence/f2-card-20261223/README.md).

## Paths and changes

| Path | Change |
|---|---|
| `rtl/f2/f2_core.sv` | The core, ring, bridges and registers on one clock, with 11 HBM ports and a drained reset |
| `rtl/f2/f2_host_bridge.sv`, `f2_word_bridge.sv`, `f2_regs.sv` | 512-bit host window, 32-bit core port, control and status registers |
| `rtl/memory/axi_lane_adapter.sv` | One HBM beat per lane beat, or two or four |
| `f2/cl/` | AWS top level, HBM wrapper, constraints and `setup_cl.sh`, which prepares AWS's build directory |
| `compiler/f2_card.py` | Host driver: load, execute, poll, collect |
| `sim/f2_cosim.py` | Gives that driver the simulated design instead of the card |
| `tools/f2/run_card.py` | Runs a decoder, compares every captured word, reports first-token and inter-token time |

## Checks

| Check | Result |
|---|---|
| Lane adapter, ratios 1, 2 and 4 | simulation and bounded proofs pass |
| `test-f2-bridges` at three stall modes | pass |
| `test-f2-core`: small decoder, 688 commands | 4,728 words match at three stall modes and after 50 aborted runs |
| Injected HBM error | reported, run rejected |
| `test-f2-core-qwen`: Qwen3 layer size, 561 commands | 173,005 words match |
| `test-f2-driver`: two programs back to back, then a memory fault | 11,596 words match; fault reported |
| Full regression on 642bbd5, all 15 suites | exit 0; `make test-rtl` has the 218 earlier checks and 12 new ones |
| Broken on purpose: reference word, address map, reset without draining | each one is caught |

The Qwen-shaped fixture has synthetic weights and few layers. Its 457,091-cycle decode step
is a simulation number, not a prediction for the full model.

## Timing in AWS's shell

| Build | Commit | Core | After placement | After routing |
|---|---|---|---:|---:|
| s2c1 | 642bbd5 | 1o | -0.595 | stopped |
| s2c2 | b0dac81 | 1n | -0.184 | +0.013, met |
| **s2c3** | **b0dac81** | **1o** | **+0.060** | **+0.001, met** |
| s2c4 | 0d6acef | 1n | -0.128 | +0.028, met |
| s2c5 | 0d6acef | 1o | not recorded | running |

The first placement missed on the command ring's path into the core (fixed by a register
slice before s2c2 and s2c3) and on the wires from the shell's host ports (later commit, more
slices and a two-step register read). s2c3 has [passed every timing
check](../evidence/f2-shell-20261223/README.md) and its image was requested on 2026-12-23.

s2c3 predates one fix: for one cycle after a core reset its status register can still show
the old fault bits. The driver does not depend on that cycle.

## Next

The card runs are done. See [the next steps](../NEXT_STEPS.md).

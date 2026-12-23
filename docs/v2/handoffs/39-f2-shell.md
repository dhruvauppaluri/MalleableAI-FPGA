# 39 · Stage 2: F2 shell, host bridges and card driver

The design decisions are in [ADR-0017](../../adr/0017-f2-shell-and-host-interface.md). All
results below are simulation. **No image exists and nothing has run on a card.**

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

## Next

See [the image steps](../F2_IMAGE_STEPS.md). The build must meet 4 ns after routing in AWS's
shell before an image is made.

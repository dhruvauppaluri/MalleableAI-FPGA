# 34 · Registered command decode, gather and scaled write port

**Simulation only. Vivado has not been run on this change**, so its effect on
timing and area is unmeasured. The paths come from the
[pre-place-and-route bottlenecks](../F2_PRE_PNR_BOTTLENECKS.md) (items 1 to 4 and 7).

## Command decode (`v2_axi_top`)

Legality used to run from the command port through the descriptor tables and a
multiply into the scratch read address in the dispatch cycle. Two register stages
now separate them:

1. `cmd` copies the port in the first cycle a command waits.
2. `*_q` registers hold every legality result and derived operand of `cmd`.

`command_ready` rises only when both hold the waiting command. The handshake,
dispatch and all side effects still share one cycle, so completion order, halting
and prefetch overlap are unchanged. A command costs two more cycles.

A stale evaluation cannot dispatch. The state that legality reads changes only
while a command runs or a warm prefetch is pending. Both end in a visible
completion, which clears `decoded`.

**Interface rule:** `command` must hold still while `command_valid` is high and
`command_ready` is low. The command ring already does this. Simulation stops with
an error if a driver breaks the rule.

This also puts a register in front of the path from `borrowed` through
`hint_owner` into prefetch legality (item 7).

## Gather (`v2_axi_top`)

The gather index, its row address and the issue check now take one state each:
`GATHER_INDEX`, `GATHER_ADDRESS`, `GATHER_ISSUE`. A gather costs two more cycles.

## Scaled unit (`v2_scaled_ops`, `v2_axi_top`)

- The write port is registered in the top, so the overflow check no longer reaches
  the bank select, the DMA write grant or the scratch write stage. No operation
  reads a word that an earlier element of the same command writes, and `done`
  still precedes the next dispatch, so the later write is not observable.
- `UNPACK` and residual add register the arithmetic before the range check, with
  `UNPACK_DRAIN` and `ADD_DRAIN`. Faults still keep every earlier element or group
  and drop the rest.
- `QMAX` registers the lane maximum before the running compare (`QMAX_DRAIN`).

Each of these operations costs one more cycle per command.

## Checks

These cover handoffs 34 to 36 together. The three commits were not regressed separately.

| Check | Result |
|---|---|
| `make test-rtl` | exit 0. The 213 checks of 38ba00a pass, plus the new UltraRAM memory check. Only cycle counts moved |
| `make test-v2-ultra`, `make test-seq-state` | pass, including the new 64- and 128-byte engine configurations |
| `make test-v2-qwen-shapes test-v2-consumers test-v2-tied` | pass at 128 components with 32, 64 and 128-byte streams |
| `make test-v2-ring test-v2-transport test-v2-context test-v2-vector-outputs` | pass |
| `make test-host` | 149 OK |
| `make lint synth synth-v2-axi` | pass |
| `make test-f2-tools` | `synth.tcl` and `qwen_ooc.tcl` pass. `test_run_synth.sh` fails on macOS, also at 38ba00a: its redaction needs GNU `sed` |

The 28-layer Qwen3 checkpoint run was not repeated.

## Simulated cycle cost (34 to 36 together)

| Workload | Before | After | Change |
|---|---:|---:|---:|
| Stories260K shape, decode per token | 23,618.5 | 23,963.5 | +1.46% |
| Same, congested memory | 36,516.3 | 36,768.8 | +0.69% |
| Same, time to first token (8-token prompt) | 105,498 | 107,723 | +2.11% |
| Qwen3 shape (128-byte streams), decode step | 608,487 | 608,677 | +0.03% |

Both workloads use synthetic weights. These are simulation cycles, not board throughput.

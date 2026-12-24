# Wide engine: from placement to routing at 250 MHz (2026-12-23)

The 32-port engine of ADR-0018 with 16 vector lanes, in AWS's small shell.

## Builds

| Build | Difference | After placement | Worst seen in routing | Latest |
|---|---|---:|---:|---:|
| c5 | first with estimated setup met before routing | +0.023 (after physical optimisation) | -0.868 | stopped at about -0.015 |
| c6 | timing fixes on the scaled unit | +0.015 (after physical optimisation) | -0.834 | stopped at -0.608 |
| **c6b** | c6, placed with `ExtraNetDelay_high` | +0.020 (after physical optimisation) | -0.595 | **+0.035, met; [on the card](../evidence/f2-wide-20261223/card/README.md)** |
| c7 | each divider lane holds its own reciprocal | -0.405 | | stopped |
| c8 | the changes below | +0.007 (after physical optimisation) | -0.483 | -0.086 after routing, missed; repair at -0.057 when stopped |

An estimate that meets timing before routing says little here. Once the router removed the
overlaps, c5 fell to -0.868 ns and needed two hours to come back. The bottom die was only 41%
full, but Vivado reported level 6 congestion in one block of it: the scratch memory (31%) and
the scaled unit (40%) around their crossbars.

## Changes in c8

| Where | Change | Why it is equivalent |
|---|---|---|
| `scratch_mem.sv`, read groups A and B | The 16 lanes are served by a rotation of the row in two steps of four-way choices, not a free 16-way choice for each lane | Every reader that uses all lanes reads consecutive words. The checker now demands that pattern |
| `v2_axi_top.sv`, vector writes | One rotation puts the lanes on their banks; before, every bank had a priority choice among all lanes | Lane l always writes the word l after the first |
| `v2_axi_top.sv`, DMA write grant | The DMA waits during any compute write, not only one to its bank | The DMA already waits when refused |
| `v2_scaled_ops.sv` | RMS normalisation and attention share one divider | They are separate states. A normalised value of 33 bits still fails the range check |

Cost: 47,959 cycles for a Qwen-shaped layer against 47,916 (+0.09%).

## A reset fault, found by these tests

Each weight port keeps its own copy of the core reset, one cycle late. The stop on new weight
reads was lifted as the reset began, so in that cycle every port could send one more read. Its
answer could have reached a run started within microseconds. `f2_core.sv` now holds the stop
for as long as the reset, and a simulation check fails on any weight read accepted in reset.
The fault is older than these changes and is present in c5, c6b and c7. It needs an aborted run
followed at once by a new one.

## Checks on the c8 source

- Shell: 18 runs with 10 or 40 aborts (three memory speeds, three seeds), four HBM faults,
  bridges at three speeds, the card driver, and the Qwen shape with 173,005 exact words.
- `simtest.sh`, all 14 suites: 13 exit 0. The main suite stopped only in `test-f2-core`, on the
  reset fault above; that target was run again with the fix.

## Result of c8

Setup misses by 0.086 ns (hold is met), so no image was made. Three groups of paths are worst: the clear of the
reader's FIFO heads from `checking_reg` in `sequence_state/reader`, the scratch write data into the
bank registers, and a sum in the scaled unit (`mh_sum2`). The repair pass had reached -0.057 ns
when the instance was stopped. The clear acts only when a failed request ends, so it could be registered for one cycle
(`hbm_striped_reader.sv`, `finishing && failed`), once checked that no new request can start in that cycle.
Also try `ExtraNetDelay_high`, which closed c6b. The checkpoint
stays on the instance's disk in `~/f2wt/w-c8`.

## Repair after routing

The AWS flow ends with `route_design`. `repair.tcl` on the build host runs `phys_opt_design`
on a routed checkpoint that misses by a little, then writes the full reports again.

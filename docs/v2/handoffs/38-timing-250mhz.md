# 38 · Stages 1d to 1o: 250 MHz after routing

Out-of-context place and route of the core alone (Vivado 2025.2, VU47P, Qwen3 size with
UltraRAM scratch, 4 ns, 1 ns port delays). There is no shell in these numbers and nothing
has run on a card. Reports: [evidence](../evidence/f2-250mhz-20261222/README.md).

## Result

**Commit 2835e48 (stage 1n) meets 4 ns after routing**: WNS +0.006 ns, hold +0.010 ns, no
failing endpoints. It uses 93,204 LUTs (7.2%), 138.5 block RAMs (6.9%), 152 UltraRAMs
(15.8%) and 921 DSPs (10.2%), all in one of the three dies. The margin is 6 ps, so any
change can lose it.

| Stage | Commit | WNS after synthesis | WNS after routing |
|---|---|---:|---:|
| 1c | 9e1fbc0 | -1.466 | |
| 1k | 730fd54 | +0.349 | -0.104 |
| 1l | 5b7d108 | +0.334 | -0.060 |
| 1m | a8ee254 | +0.532 | -0.066 |
| **1n** | **2835e48** | **+0.498** | **+0.006** |
| 1o | 5a877a0 | +0.738 | -0.363 |

Stage 1o has more margin after synthesis and still fails after routing. 4,807 endpoints
miss, most of them on the block's edge ports, which the shell build will not have in this
form. Register-to-register paths inside the core miss by 0.240 ns; they were at +0.096 ns before
routing, and about 97% of their delay is wire. Placement varies between runs, so one run each
does not show that 1o is the worse design.

## Changes

| Area | Change |
|---|---|
| Vector unit | Registered scratch reads, staged quantiser, maximum tree, square root, rotation, sigmoid and divider operands |
| Sequence engine | Ring gearbox, staged append and hint addresses, registered command copy, span, cursors and snapshot targets, UltraRAM draft tail |
| Weight engine | Grouped sums, separate issue side, split rounding and drain product, unconditional activation reads |
| Memory ports | `axi_slice` on the narrow DMA and on every lane; bursts planned a cycle ahead |
| Reciprocal pipe | Two result registers per wide product; 9 stages plus 5 per iteration, still one division per cycle |
| Command port | `command_ready` and completions are registered |

The commit messages give the paths each stage targeted. Two faults in the tests were
corrected on the way: a read-fault injection that could miss its beat, and a lane model
that raced the registered read return.

## Checks

Every stage from 1d ran the 15 suites on the build host with exit 0, and `make test-rtl`
reported 233 passing checks each time.

## Simulated cycle cost

| Stories260K shape | 1c | 1n | 1o | Change, 1c to 1o |
|---|---:|---:|---:|---:|
| Decode per token | 24,302.5 | 26,786.5 | 26,899.5 | +10.7% |
| Same, congested memory | 36,947.8 | 39,674.5 | 39,658.8 | +7.3% |
| Time to first token | 110,435 | | 125,514 | +13.7% |

These are simulation cycles with synthetic weights. This small shape shows latency most;
the Qwen3 shape has not been measured again since 1c.

## Reproduce

```sh
vivado -mode batch -source tools/f2/qwen_ooc.tcl -tclargs 8 128 4096 1
```

then `tools/f2/pnr_ooc.tcl` on the synthesis checkpoint; its header lists the options.

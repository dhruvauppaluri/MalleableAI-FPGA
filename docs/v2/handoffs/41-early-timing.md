# 41 · Finding timing trouble before placement (2026-12-24)

A build takes hours, and the last ones failed at the very end. Two causes, both visible earlier:

1. **Wiring, not logic.** Builds of the one-lane and two-lane designs started routing with slack and lost 0.5 to
   0.7 ns there. The router reported congestion level 7 next to the HBM. A count of placed registers showed
   why: the state write path took 36,896 of the 262,310 registers of that region, a 1,153-bit bus to each
   of eight lanes, for a few writes a token. An HBM port takes 256 bits a cycle anyway. Write beats are now cut
   at the source and share one 256-bit bus (`NARROW_WRITES`), and the lane adapter keeps one copy of each
   read beat (8,192 registers fewer). Extra register stages on wide buses had made this worse, not better.
2. **One deep path.** Four 32-bit comparisons in a row (16 levels) in the vector unit; now a tree.

The check: `tools/f2/early_timing.tcl` on `NAME.post_opt.dcp`, then `tools/f2/early_timing.py OUT.slack`.

| Design | Worst path before placement | After routing |
|---|---:|---:|
| One lane, 0c3df48 | -0.015 ns | +0.013 ns, on the card |
| Two lanes, with both changes | +0.283 ns | failed, see below |
| Two lanes, da90534 | | +0.009 ns, on the card |

Vivado's own assessment score is 3 ("small chance of success") for both, so it does not tell them apart.
The check sees deep logic, not congestion; for that, count registers by name in the crowded region after the
first placement, and look for wide buses that carry little.

## What the two-lane build needed after that (2026-12-24)

Logic depth was right and the build still failed: placement put long wires on paths with a full cycle of logic. The loop that
worked, five times in a day: place, group the failing paths by register name, add a register or a local copy where the wire is
long, run the quick suites, build again. A build stopped after placement costs about two hours less than a failed routing.

| Source | Worst after placement | After physical optimisation | After routing |
|---|---:|---:|---:|
| c86b870 | -0.631 ns | stopped | |
| 5e0a3d2 | -0.275 ns | -0.011 ns | -0.155 ns, stopped |
| fe36a46 | -0.107 ns | -0.088 ns | -0.292 ns, stopped |
| da90534 | +0.079 ns | | **+0.009 ns** |

- Read the worst path from a report on the placed checkpoint. The log's "Post Placement Timing Summary" is an earlier, worse number.
- Routing first loses slack and then wins it back: -0.484, -0.246, -0.153, -0.107, -0.080, -0.078, -0.103, -0.027, -0.007, +0.009 ns for
  the build that made it. The one-lane build did the same from -0.338. Judge a run by its total negative slack: this one had
  -9.5 ns at -0.080, the two that failed had -23 and -187 ns.
- What helped most: registers beside each scratch memory bank, a second copy of the command for the vector units, registers at
  both ends of each HBM port, the row choice one cycle earlier. Cost on the card: 0.8% of the speed.
- The most crowded area is the cache reader. 1015915 moves its FIFOs to block memories. It passes the regression (280
  checks) and no build of it has finished; use it for the next image.

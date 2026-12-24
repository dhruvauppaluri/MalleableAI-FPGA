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
| Two lanes, with both changes | +0.283 ns | running |

Vivado's own assessment score is 3 ("small chance of success") for both, so it does not tell them apart.
The check sees deep logic, not congestion; for that, count registers by name in the crowded region after the
first placement, and look for wide buses that carry little.

# Timing lessons: FPGA builds that missed

Read this file before every new build. It records builds that missed timing, were too big, or failed in some other way. For each one it gives the cause and the rule that stops the same mistake again.

The target is 250 MHz (4 ns) on the AWS F2 card (VU47P, three dies: SLR0, SLR1, SLR2; HBM at SLR0). Slack below is in nanoseconds (ns). Negative means a miss.

Where a value is not in the sources, the table says "not recorded". Where two sources differ, the row says so.

Last updated 2026-12-26.

## Build record

### Three-lane builds (interface 7, ADR-0027)

"Worst slack after placement" is the figure at the post-placement or post-replication step. Some figures are from the placement log, some from a later summary.

| Build | What changed | Worst slack after placement | Final result | Cause (as recorded) |
|---|---|---:|---|---|
| a1 (two lanes) | Two-lane build that passed. | -0.222 (post-placement, violated) | Met 250 MHz after routing: +0.016 ns. Measured on the card (interface 6). | Not applicable. |
| b1 | Lane C memory held in block RAM. Every fourth weight slice in SLR1, so the memory spilled into SLR1. | -0.623 (after replication; -0.636 at post-placement) | Stopped. | Lane C's memory took 640 block RAMs, most of the top die. It spilled into the middle die, where block RAM and DSPs were full. About half of the 7,469 slow paths had no logic, only long wires. |
| b2 (label inferred) | Second placement strategy on the same synthesis as b1. | -1.381 (in a log listing with no build name) | Stopped. | Not recorded. The sources say "1.38 ns too slow" next to b1. |
| c1 | First redesign. Half of lane C's memory in UltraRAM. A fifth of the weight multipliers built from logic. Four weight pieces no longer tied to the bottom die. | -1.208 (post-placement); -1.146 after replication | Stopped. | Logic multipliers added about 100,000 LUTs and crowded the die. The tool ignored the layout because the placement setting was only a hint. |
| d1 | Second redesign (label inferred). As c1, with each group of four weight pieces given its own copy of the control signals. | -1.977 | Stopped. | Not proven separately from c1: the same crowding and the same soft layout. |
| e1 | Two layouts with hard placement regions. Logic multipliers removed. | -0.908 | Stopped. | High fan-out control paths. |
| e2 | The better of the two layouts. | -0.647. Total -1502.200 ns, 7,327 failing endpoints. | Stopped in routing at -0.692 ns (total -5155), after a first estimate there of -0.420. | 2,298 endpoints from the command slice's valid into the sequence engine. 1,024 from lane_mode into the output-word enables. 405 from core reset. 416 or 581 from second_we_q (sources differ, see lesson 4). |
| f1 | Fixed chip: copies of ready and reset, register stages between dies, divider range check one cycle earlier. Regions held. Side A in the middle region. | -0.850. Total -318.654 ns, 2,285 failing endpoints. | After optimisation -0.286 (total -135). First routed timing -0.947 (total -1687); stopped there. The passing build a1 had -8 ns in total at that step. | Nine worst paths: side C's "done" signal (SLR2) into the main state machine (SLR1) through four logic levels, with no register. In routing: a 32x32 block of level-5 short-wire crowding at the bottom of SLR1 (slices 0 to 7 beside the sequence engine), which a1 did not have. |
| f2 | Same RTL as f1. Side A not held in a region. | -0.891. Total -1391.063 ns, 4,392 failing endpoints. | Stopped. It was using memory the other builds needed. | Side A not held in a region. Nothing else recorded. |
| g1 | f1 with four fixes: side completion registered, a copy of the write flags beside the DMA, a smaller multiply in the command check, one more stage on both cache-write buses. Same layout as f1. | -0.315. Total -70.316 ns, 744 failing endpoints. | **Met: 0.000 ns, no failing path** (hold +0.001). +0.005 after physical optimisation, -0.552 (total -145) with real wires, -0.091 (-10.9) after the first routing round, -0.009 (-0.026) after a placement change and a second round, 0.000 after post-route optimisation. On the card it gave every token right. | Left after placement: the sequence engine's state into sides B and C's attention units (141 endpoints, six logic levels), side B's scratch reads into the weight engine (about 220), the DMA hold flag of side C (75). |
| g2 | g1's netlist with a tighter layout (side A's scratch held to the middle die, the memory port sharers to the bottom die), placed with ExtraNetDelay_high. | -0.381. Placer warns of high congestion. | Missed: -0.193, total -220 ns, after routing and post-route optimisation. | Total -148.756 ns, 1333 failing endpoints. Long-wire congestion level 6 in the middle die, over the weight engine's slices (g1 has none there). The hold flag of side C (one register for the DMA and side A's scratch write stage) is the largest source, 267 endpoints. |
| g3 | g2's layout, placed with Explore. | -0.497. Total -243 ns at the first estimate of physical optimisation. Placer warns of high congestion. | Stopped in routing at -0.116 (total -35): g1 already ran on the card. | Total -243.141 ns, 1474 failing endpoints. Same directive as g1, so the tighter layout itself placed worse here. Long-wire congestion level 6 in the middle die (sequence engine, side A) and the bottom die. Side C's hold flag is again the largest source, 584 endpoints: if another round is needed, give it one copy per reader. |
| h1 | g1's netlist with one more register on the shared scratch's read data (SCRATCH_SHARED_PIPE 3; 0.5 to 1.5% more cycles a step), g1's layout, Explore. Full regression: 359 PASS. | -0.312. Total -247.624 ns, 2174 failing endpoints. | Stopped early in routing at -0.597 (total -485): g1 already ran on the card. | Aimed at side B's scratch reads into the weight engine, about 220 of g1's endpoints after placement. After placement those reads are gone from the list, but 909 slow paths join the HBM ports and the registers beside them, many of which landed in SLR1 (58 in g1): only a layout limit keeps them in SLR0. |
| i1 | h1 with three fixes that cost no cycle: side A's write data no longer selected by the DMA's hold, one hold flag for sides B and C, the attention unit's head addresses one cycle after the beat. g1's layout plus the port registers held in SLR0. | Not recorded. | Stopped before routing, in physical optimisation at -0.185 (total -9.4): g1 already ran on the card. | Aimed at the largest sources shared by g1 to g3: the hold flag (926 endpoints in all) and the sequence engine's state (353). |
| Two-sided build (SIDES=2) | Two position sides. | -0.84 (from a comment in the constraints file) | Not recorded. | A third of the slices in SLR2, both sides in SLR1. The region assignment was not held. |

### Earlier and wide-engine builds

| Build | What changed | Worst slack after placement | Final result | Cause (as recorded) |
|---|---|---:|---|---|
| Core, stage 1n | Register and pipeline changes. | Not recorded (+0.498 after synthesis). | Passed after routing: +0.006 ns, 0 failing endpoints. | Pass. Margin 6 ps. |
| Core, stage 1o | More register stages. | Not recorded (+0.738 after synthesis). | Failed after routing: -0.363 ns, 4,807 failing endpoints. | Most misses on the block's edge ports. Register-to-register paths lost about 97% of their delay to wire. |
| Core, stage 1c round nine | Pipeline round. | -0.145 (worst overall); +0.13 between registers | After routing: -0.104 ns, 18 failing endpoints. | Ten misses at the chip edge (fixed in round ten). Eight inside the chip, each by 0.035 ns. |
| Wide image 1 | Wide engine, first image. | -0.333 | Late in routing -0.182. Repairs reached -0.008. Final not recorded. | The ten slowest paths: a reply from one side steered a wide register on the other side in one cycle. |
| Wide c5 | First wide build with setup met before routing. | +0.023 (after physical optimisation) | After routing -0.868. Stopped at about -0.015. | Vivado level-6 congestion in one block of the bottom die. The die was only 41% full. |
| Wide c6 | Timing fixes on the scaled unit. | +0.015 (after physical optimisation) | In routing -0.834. Stopped at -0.608. | Not recorded. |
| Wide c6b | c6 placed with ExtraNetDelay_high. | +0.020 (after physical optimisation) | Met after routing: +0.035 ns. Ran on the card. | The placement directive. |
| Wide c7 | Each divider lane holds its own reciprocal. | -0.405 | Stopped. | Not recorded. |
| Wide c8 | Row rotation in scratch memory, vector write steering, DMA grant, shared divider. | +0.007 (after physical optimisation) | -0.086 after routing, missed. Repair at -0.057 when stopped. | Not recorded. |
| Qwen-size weighted accumulator | Flip-flop array. | Not applicable. | Synthesis failed to elaborate (Synth 8-3391) without a set_param line. | The array is too big for the default limit. |

## Lessons

### 1. A die assignment is only a request

**What happened.** The region file set USER_SLR_ASSIGNMENT for the slices and sides. In a crowded build the tool ignored it. Half the slices and side C landed in the wrong die (seen in c1). The tool called the setting "only a hint".

**Why.** The assignment is a soft preference. The placer can move cells when a die fills up.

**Rule.** Put each die group in a hard child pblock of pblock_CL, with IS_SOFT 0. Do not rely on USER_SLR_ASSIGNMENT alone.

**How it is checked now.** Partly. Since e1 the constraints file has hard regions, and the per-die reports of e1, e2, f1 and f2 showed them held. Each build writes a per-die utilisation report (slr.rpt). Nothing fails a build when a cell is in the wrong die.

### 2. Control signals that cross dies or drive many loads

**What happened.** The worst paths in e1 and e2 were high fan-out control signals. The command slice's valid went to the sequence engine (2,298 endpoints in e2). Lane mode drove 1,024 output-word enables. Core reset drove 405 endpoints. The FSM drove row registers in the scratch memory (360). The scratch memory comments say its memories fill much of a die, too far for one cycle from a reader.

**Why.** A signal that reaches thousands of registers across a die boundary cannot reach them all in one 4 ns cycle. Combinational control adds levels on top.

**Rule.** Register a control signal at both ends when it crosses a die. Give high-load enables and resets a copy per die or per slice group. Check the count of loads on each net before the build.

**How it is checked now.** Partly. tools/f2/early_timing.tcl lists slack, logic levels and net delay before placement. It does not count fan-out or die crossings. The comments in the RTL already call for copies per slice.

### 3. A status signal leaving a die must be registered

**What happened.** In f1, the nine worst paths ran from side C's "done" signal (SLR2) into the main state machine (SLR1). They had four logic levels and no register between the dies.

**Why.** The signal was combined with other logic on the far side of the crossing. A die crossing is slow, so the path ran out of time.

**Rule.** Register every status signal that leaves a die before it is combined with anything else. The backup build does this for the done signal.

**How it is checked now.** By reading the RTL (checklist item 7). A tool that ranks crossings before placement was tried on 2026-12-26 and dropped: on f1 it found 4 of 36 bad groups in its top 30, no better than sorting by logic levels, and 30 of the 36 did not appear in the data before placement at all. On a second build it was not tuned on (g1), 4 of its first 10 groups did fail, against 0 or 1 for simple sorting, but that is 4 of 88. Long wires only show after placement, so read the slow paths and the congestion right after it.

### 4. One register feeding two dies needs a copy in each die

**What happened.** second_we_q serves the DMA handshake and the write steering. It was the endpoint of b1's worst path (-0.623, 11 logic levels). It also appears in e2's failing list (see the record: 581 endpoints in one listing, 416 in the summary).

**Why.** One register that drives loads in two dies makes one long wire to one side. The fix is a copy in each die, with the same inputs.

**Rule.** Any register that drives loads in two dies gets a copy in each die. Keep the copies in step and test them together.

**How it is checked now.** Not checked yet. The backup build uses a nearby copy of the "lane is writing" signal for memory loading. No script checks for shared registers.

### 5. Logic multipliers in place of DSPs crowded the die

**What happened.** To save DSPs, a fifth of the weight multipliers were built from logic (c1, d1). The change added about 100,000 LUTs. The die filled up and the wires got longer. The builds missed by 1.15 and 1.98 ns after placement. The next version dropped the logic multipliers.

**Why.** A logic multiplier uses many LUTs and routing. On a die that is already full, the extra LUTs make everything else slower.

**Rule.** Keep multipliers on DSPs. Use a logic multiplier only after counting the LUTs it adds and checking the fill of its die.

**How it is checked now.** Not checked yet. The option is gone from the RTL and from the constraints file.

### 6. A legality check should use only the bits legal values need

**What happened.** A command-check path multiplied wide values, and the check had many logic levels. The fix replaced the wide multiply with a much smaller one.

**Why.** A multiply of wide values adds levels to the path. A legality check does not need every bit of its operands.

**Rule.** Use only the bits that legal values can have. Check the width of each operand in a check before the build.

**How it is checked now.** Not checked yet. The sources do not tie the "12 levels" figure to this path. The regression tests the results, not the path width.

### 7. A good estimate is not a routed pass

**What happened.** Several builds met 250 MHz before routing and then missed after routing:
- Stage 1o: +0.738 after synthesis, -0.363 after routing.
- Wide c5: met setup before routing, -0.868 after routing.
- Stage 1c round nine: +0.35 after synthesis, -0.145 after placement, -0.104 after routing.

Only the routed result counted.

**Why.** Synthesis and placement estimates leave out wire delay, which is most of the delay on these paths. Several runs of one design can differ by about 0.5 ns.

**Rule.** Judge 250 MHz only after routing. A pass with a margin of a few picoseconds is one placement, not a safe clock. Re-run placement before relying on it.

**How it is checked now.** Partly. The build chain (s2-chain.sh on the build host) places, routes and reports after routing. The margin rule is not in the chain.

### 8. Crowding in one block breaks timing, even when the die is not full

**What happened.** The layout that passed had the bottom die at about 80% full. A layout at 96% was judged too tight, and an 85% build was rated 3 out of 5 by the early assessment tool (the two-lane build got 5). In wide c5, the bottom die was only 41% full, but Vivado reported level-6 congestion in one block. About half the slow paths in b1 had no logic, only long wires.

**Why.** Timing fails where a block is crowded. Whole-die fill hides this.

**Rule.** Aim for about 80% or less of DSPs and block RAM in each die's block. This comes from one passing build and two risky ones, not from a tested limit.

**How it is checked now.** Partly. Each build reports utilisation per die. There is no gate on it.

### 9. Count the resources the shell keeps

**What happened.** The layout assumed 2,880 usable DSPs in the bottom die. The shell takes part of that die, so only 2,544 are free. The layout would have used 96% of the free ones.

**Why.** The shell's footprint was not counted in the plan.

**Rule.** Plan from the free counts after the shell's share, not from the die totals.

**How it is checked now.** Not checked yet. The constraints file records the number. No script checks the budget.

### 10. Out-of-context runs can leave ports unconstrained

**What happened.** The December 2026 notes say the out-of-context runs set no input delays. Every path from the command port was therefore unconstrained, and those paths looked better than they were.

**Why.** Without an input delay, Vivado does not time the path from the port.

**Rule.** Set input delays on the command port and the AXI ports for every run that reports timing.

**How it is checked now.** Partly. tools/f2/pnr_ooc.tcl sets input delays and HD.CLK_SRC for place-and-route runs. The synthesis-only script (tools/f2/qwen_ooc.tcl) does not set them.

### 11. Every build needs its settings written down

**What happened.** The Qwen-size weighted accumulator does not elaborate without a set_param line (dissolveMemorySizeLimit). The placement directive ExtraNetDelay_high helped wide c6b and was used for a three-lane build. The directive is not in the repo at all.

**Why.** A setting that is only in one script is easy to forget in the next build.

**Rule.** Every build script sets the same settings. Write the placement directive and the set_param lines in this file for each build.

**How it is checked now.** Partly. tools/f2/qwen_ooc.tcl sets the limit, and tools/f2/test_synth_tcl.sh checks that the line is there. The placement directive lives in build scripts on the build host and is not in the repo.

### 12. Copies of a reset must stop together

**What happened.** Each weight port kept its own copy of core reset, one cycle late. A weight read could be accepted in the reset cycle. Its answer could reach a run started within microseconds. The fault was present in c5, c6b and c7. It was found by tests, not by timing.

**Why.** Reset copies that start late let one more operation through.

**Rule.** Every copy of a reset or stop signal must take effect in the same cycle. Test an aborted run followed at once by a new one.

**How it is checked now.** Checked. f2_core.sv holds the stop during reset, and a simulation check fails on any weight read accepted in reset (handoff 40).

### 13. A watcher or test must prove what it claims

**What happened.** Several process mistakes:
- Watchers reached their time limits and sent alerts. The alerts were false.
- A watcher's remote command ended with a failed cat, so every check was read as a lost connection.
- A watcher's exit test joined a file test with a grep for "rror|fail" over two log files that did not exist.
- A divider test ran twice at once, and both copies wrote the same file.
- A test script's 60-second limit stopped a run that was still going.
- A checker script had a known mistake that caused the only failure in one run.
- A leftover compiler from a stopped run wrote to the same log.

**Why.** A watcher that reads the wrong files, or stops on the wrong condition, can report a pass or a failure that did not happen.

**Rule.** Before a watcher starts, check that every log it reads exists for this build. Its exit test must read only this build's files. Restart it when its time limit ends. Run the regression on the exact source being built.

**How it is checked now.** Partly. The later watcher warns on low disk. The regression was confirmed to test the same code as the build.

### 14. Check disk space, and stop jobs by their process ID

**What happened.** The build host's disk was at 96% with 5.3 GB free during the wide builds. It was at 100% with 708 MB free during the three-lane builds. One stop command matched its own shell and did nothing. An earlier stop did not take, so two simulator builds wrote over each other.

**Why.** A full disk can stop a build mid-run. A stop by name can match the wrong process or none.

**Rule.** Set a free-space floor before the build and stop the chain below it. The floor is not recorded in the sources. Stop jobs by their recorded process ID. Confirm none remain before a new start.

**How it is checked now.** Partly. A disk watch script exists on the build host (its name appears in a listing). The later watcher warns on low disk. The floor is not written down.

### 15. Two matching pipelines must keep the same length

**What happened.** A planned fix added a register stage to the cache-write data bus only. The address bus beside it relies on having the same number of stages. The change was refused in review, before it was built. Both got the stage.

**Why.** The slow path was in the data bus, so only that bus was looked at. The rule was in a comment in the code.

**Rule.** Before adding a stage, look for a bus that must arrive in step with it, and change both.

**How it is checked now.** Only by reading. The short simulations do not test write order with stalls on that path; the full regression has to run.

### 16. The floorplan in the repo must be the one that is built

**What happened.** The builds used newer layouts from the build host while the repo kept an older one, with a setting that no longer existed.

**Why.** The layout was to be copied back only once a build had won.

**Rule.** Copy the layout into the repo when the build starts, not when it ends.

**How it is checked now.** Not checked yet. Compare the two files before a build.

### 17. Slack after optimisation does not show crowded wiring

**What happened.** f1 reached -0.286 ns after optimisation and -0.245 at the router's first estimate. With real wires it fell to -0.947 (total -1687). Wide c6 did the same (+0.015, then -0.834).

**Why.** Too many short wires were needed in one 32x32 block. The estimates assume that every net gets a direct route.

**Rule.** After placement, read the congestion report next to the slack. A short-wire or global area of level 5 or more is a reason to change the layout or the placement directive, not to wait for the router. The same design placed with ExtraNetDelay_high closed after c6.

**How it is checked now.** By reading report_design_analysis -congestion after placement.

**A sign at the start of routing.** The router prints `[Route 35-448] Estimated Global/Short routing congestion is level 5`
only when it expects detours. e2 and f1 printed it and both missed by 0.7 ns or more. a1, which passed, did not. The other
warning, `[Route 35-581] Estimated Timing congestion is level 6`, says little: a1 printed it too.

**Do not give up on the first routed number.** g1 stood at -0.552 ns (total -145) with real wires and still met timing after two more
hours in the router: Route AggressiveExplore changed the placement of a few cells (its "Incr Placement Change" phase) and routed again.
What mattered was the total, and that no area of short wires was crowded. f1 (total -1687) was stopped at this point, and e2 (-5155).

### 18. Keep a block with its readers, and port registers with their ports

**What happened.** Side A's scratch memory only had a wish for SLR1. In f1 most of its UltraRAM went to SLR0 while its readers stayed in SLR1. Some registers beside the HBM ports went to SLR1, so the port's ready had to cross a die in one cycle.

**Why.** Both were left to the placer.

**Rule.** Every large memory and every register next to a fixed port gets a hard region. Count first that they fit (`get_sites -of_objects` on the region).

**How it is checked now.** In the layout since g2. The fit was counted before the build.

## Checklist before a build

Read this file first. Then go through these items. Do not start until each one is ticked.

**Before the build**
1. Read this file. Note the lessons that touch this build.
2. Record the source commit and the hash of each RTL file.
3. Check free disk on the build host against the floor (lesson 14). Stop if it is below.
4. Check that no other build, watcher or regression is running. Stop old jobs by process ID (lesson 14).
5. Run the regression on this exact source. Do not start the build until it passes (lesson 13).
6. Check that each die group has a hard pblock with IS_SOFT 0 (lesson 1).
7. List every signal that crosses a die. Each has a register at both ends (lessons 2, 3).
8. List every net with hundreds of loads. Each has a copy per die or per slice group (lesson 2).
9. Each register that feeds two dies has a copy in each die (lesson 4).
10. No DSP is replaced by logic unless its LUT count and die fill were checked (lesson 5).
11. Each legality check uses only the bits legal values need (lesson 6).
12. Count the DSPs, block RAM and UltraRAM left after the shell's share (lesson 9).
13. Aim for about 80% or less of each die's block (lesson 8).
14. Input delays are set on the command port and the AXI ports for every timing run (lesson 10).
15. The build settings are in the script: dissolveMemorySizeLimit and the placement directive. Write the directive in this file (lesson 11).
16. Run the early check before placement (tools/f2/early_timing.tcl, about 15 minutes). Read the slack list (lesson 7).
17. Each watcher reads only this build's logs, restarts when its time limit ends, and warns on low disk (lessons 13, 14).
18. Compare the layout in the repo with the one the build uses (lesson 16), and check that matching pipelines have equal stages (lesson 15).
19. Plan the time. Earlier runs took about 1 hour for synthesis, 80 minutes for placement, and 2 hours from the start of routing to the first timing result.

**After the build**
20. Judge 250 MHz only after routing. A pass with a margin of a few picoseconds is one placement (lesson 7).
21. Add the build to the record above: name, change, slack after placement, result, cause, and the rule.
22. If the build misses, write the cause and the rule before the next build starts.

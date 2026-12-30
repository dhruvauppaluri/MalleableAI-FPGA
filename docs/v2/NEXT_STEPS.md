# V2 next steps · 2026-12-30

**Newest:** Qwen3-1.7B runs with its own guessers, 1.58x ([E27](workload-guessers/LOG.md)). Open: a GPU with trained drafters, what each part of the integer form costs in quality, energy of the whole card, several users at once.

**Now:** 667.5 tokens/s on the usual texts and 578.0 on new prompts, measured on the card ([state](PROJECT_STATE.md)). The guessers now follow the person
([card run](evidence/following-guessers-20261229/README.md)). A program stays loaded and serves chats
([ADR-0028](../adr/0028-resident-program.md), run on the card: 557.6 tokens/s on eighteen fresh people, first token 5 to 38 ms). Used up without a new image: choosing steps better ([E17](workload-guessers/LOG.md)), more training of the same kind (E22), the wait
between steps (1.6% left). Open: a public prompt set, energy of the whole card. Also without a new image: measure a GPU that also guesses. With a new image:
a wider path into the attention unit and more than 4,096 tokens of context. The sections below are in the order they were written.

## Agreed order (owner, 2026-12-22)

1. **Core timing.** Repeat place, rank, fix and re-test until the Qwen3-size core meets
   4 ns (250 MHz) after routing. The later steps wait for this, although the shell could
   run the core on a slower clock.
2. **F2 shell.** HBM, host control, command ring and clock crossings; time the whole design.
3. **Card.** Build the image (AFI), load it, check output tokens against the bit-exact
   reference, then measure time to first token, inter-token latency and tokens/s.
   The owner approved creating the AFI on 2026-12-22. Other new paid resources still
   need a yes.
4. **Learned scheduler (SSM) study.** A small host-side model reads the
   [hardware counters](TELEMETRY.md) as a sequence and predicts the cost of each legal
   runtime setting. The scheduler picks the cheapest, including switching cost. Metrics:
   latency, time to first token, inter-token latency, tokens/s, utilisation, memory
   stalls and scheduling overhead, on held-out workloads.

Conditions for step 4:

- Compare in this order (owner, 2026-12-22) and move up only when the next model clearly
  wins on held-out workloads: best fixed setting, linear model, small MLP or GRU, small
  diagonal SSM (8 to 32 states), then a tiny Mamba only if the diagonal SSM beats the
  simpler models and leaves clear room. Start from `optimizer/temporal.py`. Keep the
  analytical cost model as a reference.
- An earlier decoder experiment found equal cycles for the fixed eight-column and SSM
  policies ([PROJECT_STATE](PROJECT_STATE.md)), because one setting always won. First
  sweep the runtime settings on the card (prefetch, batch, block layout, placement) and
  measure how far the best setting per workload beats the best fixed one. If that gap is
  small, no predictor can help, and new runtime settings come first.
- The gap on the card, not simulated cycles, decides whether the SSM is worth training.

Status, 2026-12-23: steps 1 to 3 are done. [Qwen3-0.6B decodes at 18.1 tokens/s on the
card](evidence/f2-card-20261223/README.md), bit for bit. Step 4 is next, with one warning from
those counters: matrix work is 85 to 90% of a decode step and is never starved. A runtime
setting that leaves matrix work alone can therefore gain at most about 1.17x on this
workload. A wider matrix engine is the larger lever for tokens/s.

Later on 2026-12-23 the compiler alone raised that to 24.1 tokens/s on the same image, and the
owner put the wider engine ahead of step 4 ([ADR-0018](../adr/0018-wide-weight-engine.md)).
It meets 250 MHz after routing and [decodes at 151.3 tokens/s on the
card](evidence/f2-wide-20261223/card/README.md), bit for bit.

Status, 2026-12-24: [485.3 tokens/s on eight real texts](evidence/two-lane-guesser-20261224/README.md), with a
guesser on the chip and two position lanes. The owner's order from here: test an SSM as the guesser again, at
equal size and with the training that works now, then write the paper around the guesser.

Status, 2026-12-25: a faster step exists in simulation, not on the card. All heads of a layer in one attend
([ADR-0025](../adr/0025-heads-in-one-attend.md)), cache writes in flight ([ADR-0026](../adr/0026-writes-in-flight.md)) and joined
matrix passes take a step of two tokens from 28,723 to 26,315 cycles, bit for bit. Estimate for the card, eight usual
texts: 492 to about 535 tokens/s; twelve unseen prompts: 436 to about 475. The image needs interface 6 and programs built with `live_run.py --spans`. It has not been placed and routed, and the
present image has 0.009 ns to spare, so timing is the open question. The owner decides when the instance starts.

A new guesser, trained on 10 million tokens of the model's own writing, needs no chip change: 1.412 to 1.499 tokens a step (+6%) on the 12 prompts
of `tools/f2/prompts/fresh.json` in software. On the card, same image: 444.5 to 469.5 tokens/s on those prompts, 435 to 466 on the twelve of 12-24, unchanged at 491 on the usual texts
([evidence](evidence/own-text-guesser-20261226/)).

Ruled out by our own tests on Qwen3-0.6B: 4-bit weights (at best 87.9% the same token on its own text, 90% needed) and lossless
coding of the INT8 weights (1.13 to 1 at best). The main clock has no room; the memory ports run at 250 of a possible 450 MHz,
which pays only with a wider matrix engine.

Status, 2026-12-26: both are on the card. Two lanes with all heads in one attend: [540.8 tokens/s on the usual texts, 514.2 on twelve new
prompts](evidence/heads-together-20261226/README.md). Three lanes with a second guesser: [667.5 and 578.0](evidence/three-lanes-20261226/README.md).
The chip has no timing to spare. What can still raise the speed without a new image is a better pair of guessers.

## Future plan: guess several tokens ahead with an SSM (owner, 2026-12-24)

After the paper. Today's guesser proposes one token, right after the model has read everything before it, and there an SSM memory
gave no practical gain ([ADR-0023](../adr/0023-guesser-on-the-chip.md)). For the second and later tokens ahead the model has not yet read the
guesses in between, so the guesser must carry them itself. That is where a memory may pay.

1. **Software first, no chip work.** Extend `guesser_train.py` to 2, 3 and 4 tokens ahead. Compare at equal weights, each with its best sampling:
   the present network fed with its own guesses, the same with an SSM memory, and copied guesses. Start the SSM from the trained
   network without memory. At least two seeds, held-out subjects, all kinds of text.
2. **Work out the gain.** Tokens a step against the cost of 3 or 4 positions. The second lane took 78,205 LUTs; four input vectors a pass now
   carry two positions, so more positions need more vectors a pass or a second pass. Measure that cost in simulation.
3. **Build only if** the estimate, all costs counted, beats the present design by at least 10% on the texts of other kinds.

Result, 2026-12-25 ([evidence](evidence/two-ahead-20261225/)): steps 1 and 2 are done for two tokens ahead. The SSM memory gives 0.4% more tokens a step than
the same network without it, so it is left out. A third lane without memory is worth about 11% by estimate if it looks ahead only when the first guess is
sure, and needs a matrix engine of six inputs. That is just over the 10% rule, so it waits until the interface 6 image is measured on the card.

Prior work: H-Spec and Mamba Drafters (links below) already draft blocks with Mamba in software. The open question is the worth on a card.

## Next levers for tokens/s (2026-12-23)

1. **Attention.** A step costs 5.67 ms plus 0.0197 ms for each token of context. From about 290
   tokens the second part is the larger one. More attention lanes, or running attention while the
   matrix engine works on the next projection, helps every text.
2. **A guesser on the card.** Learned guesses gain 3% only if they cost under about 0.1 ms. On
   the host they take 0.95 ms and lose.
3. **An image from the c8 source**, which holds the reset fix
   ([handoff 40](handoffs/40-wide-engine-timing.md)).

## Direction under discussion: a small model inside the accelerator (2026-12-23)

The study so far put small models where little could be won (scheduling, 2.2%) or where their time
cost more than they won (guesses on the host). Two better places, neither built nor tested here:

| | Read fewer past tokens | Guess several tokens ahead |
| --- | --- | --- |
| Estimate | About 2.1x at 700 tokens if 75% of the past is skipped (from the measured step line, picker's cost not included) | (1 + p) / cost of a pair: at p = 0.6, 1.03x at today's 1.56, 1.14x at 1.4, 1.33x at 1.2 (guesser's cost not included) |
| Output | No longer exact; needs a quality gate | Exact |
| Hardware | A picker, and a reader that skips cache entries | Guesser on the card, and a second position that costs less |
| Known work | [KVpop](https://arxiv.org/abs/2607.05061) (learned eviction, first shown with an xLSTM scorer; Qwen3-4B keeps 98% of its score on two maths benchmarks at 75% compression), [TokenButler](https://arxiv.org/abs/2503.07518); hardware: [Titanus](https://arxiv.org/abs/2505.17787), [FAST-Prefill](https://arxiv.org/abs/2602.20515) (prompt only) | [H-Spec](https://arxiv.org/abs/2609.24197) (Mamba from the target's last hidden state, block of drafts), [Mamba Drafters](https://arxiv.org/abs/2506.01206); hardware: [SPECTRA](https://arxiv.org/abs/2609.24847), [SpecMamba](https://arxiv.org/abs/2509.19873) (Mamba target) |

Neither idea is new. A short search found no FPGA design that puts such an SSM beside a transformer it
serves; search further before claiming that. What could be new is the measured worth on a card, with
all costs counted.

First step, on the laptop only: skip past tokens in Qwen3-0.6B with simple rules (recent window, first
tokens, attention sums), then with a small model with and without memory, and measure agreement with the
full model. Fix the texts, the measure and the lowest acceptable quality before looking at results. Stop if the rules
already reach what a model could, or if quality fails at every useful level.

## F2 timing after Stage 1c (superseded by handoff 38)

Qwen3-size WNS is -1.466 ns at 4 ns after synthesis, with UltraRAM scratch
([handoff 37](handoffs/37-stage1c-pipelines.md)).

1. Read the first out-of-context place and route at 5 ns (`tools/f2/pnr_ooc.tcl`).
2. Fix the paths it ranks worst. The post-synthesis candidates are the scratch read
   address, the segment, copy and beat addresses, and the `weight_stream` group sums.
3. Shell integration. Any paid AWS step needs the owner's approval.

## F2 Stage 1 timing (2026-12-19, branch claude/f2-stage1-timing)

Vivado OOC on the F2 instance, VU47P, 4 ns. Post-synthesis estimates only.
Baseline-config WNS went from -7.20 ns to -4.70 ns in three iterations
([handoffs 30-33](handoffs/33-timing-borrowed.md)). The Qwen3-size build fits
logic (40% LUTs) but uses 67% of block RAM before the shell
([evidence](evidence/f2-qwen-20261218/README.md)). Items 1 and 2 below are
done. Work from [the pre-place-and-route bottlenecks](F2_PRE_PNR_BOTTLENECKS.md):
registered command decode, registered scaled write port, gather and QMAX stages,
then the Qwen-size write-data assembly and a banked `weighted` accumulator,
then input delays and a relaxed-clock OOC place and route.

See the [local plan audit](LOCAL_PLAN_AUDIT.md) for current evidence and open hardware gates.

Use [the remaining work plan](REMAINING_WORK_PLAN.md) for the milestone IDs
and [the Qwen3 evidence](evidence/local-expansion/README.md) for actual coverage.
The plan is a snapshot from before the Qwen3 compiler changes.

1. Run Vivado OOC on the current top at 65,536 scratch words, 128 components
   per head, 28 sequence descriptors and 4,096 scores. Save the hierarchical
   utilization, worst paths and setup slack before picking pipeline cuts.
   A paid host requires explicit approval.
2. Check the eight-query score banks and weighted accumulators in Vivado.
3. Route [migration](handoffs/15-migration.md) to physical DDR in the shell.
   Connect the command ring to the shell.
4. Preserve the consumed Qwen3 splits. Use the [measured projection traffic](handoffs/26-traffic.md) and qualify additional model families independently.
5. Preserve the [14-frame reader checks](handoffs/27-reader-safety.md) when
   changing lane parameters. Verify physical response ordering in the shell.
6. Use the F2 shell and HBM benchmark only after approval for each paid action.
   Record measured results separately from simulation.

## Historical timing evidence

## Vivado re-run after M1-M3 (2026-12-03, commit d052ebb, xcvu47p, 4 ns, LOCAL_WORDS=12288)

Evidence: [f2-baseline-20261203](evidence/f2-baseline-20261203/), [f2-hier-20261203](evidence/f2-hier-20261203/).
Post-synthesis estimate, no placement.

| | Before (f2-ooc) | After |
| --- | ---: | ---: |
| Worst setup slack | -70.9 ns | -11.8 ns (hier run -12.6 ns) |
| Logic levels, worst path | 717 (601 carry) | 72 (22 carry) |
| Whole design LUTs | 239,636 | 104,003 (69,764 as LUTRAM) |
| `v2_scaled_ops` LUTs | 101,107 | 11,133 |
| `stream_gemv` RAMB18 / DSP | 1,024 / 16 | 32 / 142 |
| Scratch | registers (Synth 8-4767) | LUTRAM, 85,737 LUTs; 8-4767 count 0 |

The fixes worked. The design is still about 64 MHz, not 250: the worst path chains two
combinational scratch reads (exponential-table lookup, then a second read feeding a
`rope_product` DSP) into a scratch write enable. **M3b: register the scratch read data and
pipeline the consuming loops**, then re-run `tools/f2/run_synth.sh`.

**M3b done (2026-12-03):** product scratch is block RAM with registered reads and a
registered write port; every reader presents its address one cycle early. Bit-exact;
+1.5% decode cycles. Evidence: [sync-scratch-20261203](evidence/sync-scratch-20261203/).
Next: re-run `tools/f2/run_synth.sh` on F2. Expect the scratch LUTRAM (~70k LUTs) to
become about 72 block RAM pairs and the double-read path to disappear; the next limits
are likely the arithmetic after the read register (RoPE multiply/round, attention score
scaling, `invalid` fan-in to the write port).

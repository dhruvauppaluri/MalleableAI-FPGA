# Idea summary: decoding a small LLM bit for bit at the width of HBM

Input for the hardware paper (FCCM). By the PaperOrchestra method this file holds no results.
Numbers live only in [experimental_log.md](experimental_log.md).

## Problem

Decoding one sequence reads every weight once a token, so the weight bandwidth an FPGA can
turn into arithmetic bounds its speed. An HBM device offers 32 ports of 32 bytes a cycle at
the core clock. Collecting them in one place costs wires that cross all three dies of a
VU47P and make 250 MHz hard to reach. Many accelerators also approximate non-linear
operations, which leaves open whether the hardware computes the model that was evaluated.

## Method

1. **Compute beside the port.** Each HBM port feeds its own slice: FIFO, activation bytes,
   multipliers and adder tree. Only two partial sums and a scale leave a slice.
2. **Two inputs in one weight pass.** The projection is residual-corrected INT8,
   `W0 X0 + W1 X0 + W0 X1`, where X1 is the part of the activation X0 loses. One DSP forms
   the products of a weight with both parts.
3. **One integer contract.** An integer reference defines every output word, including
   normalization, softmax and rotary encoding. Simulation and card are held to it exactly.
4. **Timing as part of the design.** Where the critical paths appeared as the core grew, and
   the registers that removed them without changing a result.

## Questions

- **Q1** How many tokens a second, and how close is a step to the time the weights alone need?
- **Q2** Where does the rest of a step go before and after widening the engine?
- **Q3** What do the slices cost in LUTs, DSPs and memory blocks, and what limits the clock?
- **Q4** How does speed change with context length and with two requests sharing a pass?

## Comparison with other work

Models, precisions, boards and conditions differ, so published speeds are listed with their
conditions and never ranked by tokens a second alone. Weight bytes read per second over the
memory's rated bandwidth is the fairer figure, and is given only where a paper states both
inputs. Simulated and estimated speeds are marked as such.

## Claims this paper may make

Only those the log supports, from the card. No statement about power (not measured) and none
about model quality beyond the project's earlier integer evaluation.

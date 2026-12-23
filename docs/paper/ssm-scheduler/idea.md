# Idea summary: a small state-space model as the run-time scheduler of an LLM accelerator

Input for the PaperOrchestra pipeline (COLM 2026). By that method this file holds no results.
Numbers live only in [experimental_log.md](experimental_log.md).

## Problem

An FPGA accelerator for transformer inference has settings that can change between
commands. The best value may depend on hidden, slowly changing conditions: how bursty the
requests are, how full the KV cache is, how congested memory is. A fixed setting cannot
follow them, and a rule that sees only the last observation reacts late.

## Method

A diagonal linear state-space model on the host reads one observation per scheduling step,
from the accelerator's hardware counters and the request queue:

    h[t] = a * h[t-1] + (1 - a) * (B x[t])      a in (0,1)^n, elementwise, n = 8 to 32
    cost(u) = w . [1, s(u), x[t], h[t]]          for each legal setting u

`x` holds counters of finished work only, `s(u)` describes a candidate setting. The scheduler
runs the cheapest legal setting, counting the cost of switching. An update is a few dozen
multiply-adds. The model never changes a numeric result: every legal setting yields the same
tokens, bit for bit.

## Hypotheses, fixed on 2026-12-23 before the new experiments

- **H1, there is something to win.** The best setting per step beats the best fixed setting
  by at least 5% on held-out workloads. If not, no scheduler can help.
- **H2, memory helps.** The SSM recovers more of that gap than models without memory
  (linear, MLP) with the same inputs.
- **H3, small is enough.** The SSM matches a GRU at lower decision cost.

## Decisions to study

1. Per-decoder settings: prompt batch (1 or 2) and the attention prefetch hint.
2. Serving several requests: after each step, continue decoding or process a chunk of a
   waiting prompt, and how large a chunk. Large chunks shorten the wait for a first token and
   stall running streams. The right size depends on arrivals to come, which is where a
   memory of past arrivals could matter.

For decision 2 each request keeps its own KV cache in external memory. A change of request
rewrites two address registers per layer; the compiler's `turns` option emits any legal
interleaving, so a policy's choices can be replayed on the card.

## Claims this paper may make

Only those the log supports. If H1 fails for a decision, the paper says so. If the SSM ties a
simpler model, the paper reports the tie. "Useful" means a measured gain on held-out
workloads over the best fixed setting and over the best model without memory.

## What is already known (abstracts read on 2026-12-23)

- An SSM that guesses tokens from the main model's hidden state is **not new**.
  [H-Spec](https://arxiv.org/abs/2609.24197) starts Mamba modules from the last hidden state
  and drafts blocks of tokens on GPUs; [Mamba Drafters](https://arxiv.org/abs/2506.01206) uses
  Mamba as the draft model.
- [EAGLE](https://arxiv.org/abs/2401.15077) drafts from hidden states;
  [Dynamic Speculation Lookahead](https://arxiv.org/abs/2405.04304) decides how far to guess.
- [SpecMamba](https://arxiv.org/abs/2509.19873) speculates on an FPGA, for Mamba as the main model.

Our search found no SSM guesser paired with an FPGA running a transformer, which is not proof
that none exists. The paper may claim: the cost of checking a guess when an engine takes two
inputs a weight pass, exact output, a comparison of simple and learned choices on that
cost, and speeds measured on the card. It may not claim the SSM guesser as its own idea.

# Experimental log: SSM scheduler

The only source of numbers for the paper. Each entry names its source: **card** (AWS F2,
hardware cycle counter), **simulation** (RTL, cycles only) or **trace-driven** (a simulated
request queue using costs measured on the card). Failed and tied results stay in.

## Protocol, fixed on 2026-12-23

- Baselines, in order: best fixed setting (chosen on training workloads), a hand-written
  rule, linear, MLP, GRU, diagonal SSM. The per-step oracle gives the upper limit.
- Split by workload, never by random rows. Tune on validation workloads; use the held-out
  ones once. At least five seeds; report the mean and a 95% interval.
- Metrics: tokens/s, time to first token, time between tokens (median and 95th percentile),
  share of the oracle gap recovered, and decision time. Decision time counts as cost.
- Every run must match the integer reference word for word.

## E0. Earlier decoder study (simulation, 2026-11)

Source: [SSM_SCHEDULER_DESIGN.md](../../v2/SSM_SCHEDULER_DESIGN.md). Choice: 2, 4 or 8 matrix
columns; 20 held-out decisions.

| Policy | Cycles |
| --- | ---: |
| Oracle, fixed eight columns, and the SSM in fixed point (all equal) | 97,801 |
| Feedback rule | 99,444 |
| Fixed four columns | 99,541 |
| Fixed two columns | 103,491 |

Cost prediction error (mean absolute, cycles): analytical 267, SSM 287, GRU 370, linear 723,
history MLP 1,271, MLP 2,450.

Finding: one setting always won, so the SSM gained nothing. It predicted cost better than
the other learned models, but the analytical model was slightly better still.

## E1. Baseline speed (card, 2026-12-23)

Qwen3-0.6B, 32 prompt and 32 generated tokens, 128-byte weight engine at 250 MHz, every
checked word equal: 24.1 tokens/s, first token 587.8 ms, 41.573 ms between tokens.

## E2. Per-decoder settings on the wide engine (simulation, in progress)

Qwen shape, synthetic weights, two layers. Not a card result.

Fast memory (no added stalls), two decode steps, cycles. Every output word matched.

| Prompt | Prefetch hint | Prompt batch | Prompt cycles | Decode steps |
| ---: | --- | ---: | ---: | --- |
| 2 | off | 1 | 187,062 | 91,553 and 92,065 |
| 2 | off | 2 | 152,715 | 91,553 and 92,065 |
| 2 | on | 1 | 187,068 | 91,559 and 92,071 |
| 2 | on | 2 | 152,715 | 91,559 and 92,071 |
| 16 | off | 1 | 1,505,120 | 96,853 and 97,205 |
| 16 | off | 2 | 1,230,130 | 96,853 and 97,205 |
| 16 | on | 1 | 1,505,192 | 96,859 and 97,211 |
| 16 | on | 2 | 1,230,109 | 96,859 and 97,211 |

Finding: a batch of two always wins, by 18%. The hint costs 6 cycles in each decode step and
never helps by more than 21 cycles. With fast memory there is no trade-off to learn.

Uneven memory (added stalls), one decode step. With a 16-token prompt all four runs hit a
500-second limit and gave no result, so these use shorter prompts:

| Prompt | Prefetch hint | Prompt batch | Prompt cycles | Decode step |
| ---: | --- | ---: | ---: | ---: |
| 2 | off | 1 | 595,519 | 296,335 |
| 2 | off | 2 | 460,959 | 296,537 |
| 2 | on | 1 | 595,563 | 296,295 |
| 2 | on | 2 | 460,959 | 296,537 |
| 6 | off | 1 | 1,792,352 | 302,403 |
| 6 | off | 2 | 1,388,142 | 302,715 |
| 6 | on | 1 | 1,791,650 | 301,735 |
| 6 | on | 2 | 1,388,142 | 302,715 |

Finding: the same. A batch of two wins by 23%, and the hint is worth at most 0.2% of a
decode step. H1 fails for the settings of a single request.

## E3. The same settings (card)

Not run.

## E3b. Two requests in one weight pass (simulation, 2026-12-23)

Qwen shape, synthetic weights, one layer, fast memory. Three requests over six turns; all
31,083 checked words equal those of each request run alone.

| Turn | Cycles |
| --- | ---: |
| Two prompt positions of one request (first turn, includes setup) | 81,580 |
| Two prompt positions of another request | 76,338 |
| Positions of two different requests, three turns | 76,616, 77,295 and 77,745 |
| One generated position | 47,252 |

Finding: a shared turn takes 1.62 to 1.65 times as long as a single one and advances two
requests, so it raises throughput by 1.22 to 1.23 times. This is the first setting with a
trade-off: throughput against the time to each request's next token.

## E4. Several requests (trace-driven)

Not run with card costs yet.

### Exploration before the study (2026-12-23, estimated costs, not evidence for the paper)

Queue model `optimizer/serving/queue.c`; step costs scaled from simulated cycles. Four
settings, chosen every 50 ms; price = waiting for a first token plus lateness of running
streams. The reference scheduler knows all future arrivals and simulates each setting to the
end of the trace.

- A first version of the reference looked only 0.4 to 1.5 s ahead. It lost to the best
  fixed setting in most cases, so it was a bad reference and was replaced.
- Steady average load (0.3 to 1.0), smooth and bursty arrivals, gap limits of 8, 12 and
  20 ms, lateness weight 1 and 10: the reference beats the best fixed setting of the same
  case by 0.1% to 5.5%. One case of 48 passes 5%. H1 fails for steady load.
- With an 8 ms limit and lateness weight 10 the best fixed setting changes with load: single
  turns at low load, shared turns at high load. The limit lies between the estimated times
  of a single and a shared turn. A gap between adaptive and fixed scheduling can only be
  expected there, for traffic whose load changes. The study must say how narrow this
  region is.

- Traffic whose load changes: a queue rule (shared turns while at least k requests are
  present, else single turns) beats the best fixed setting by up to 14%. The reference that
  knows the future adds 0.1% to 2.2% on top of the best rule of each case. H1, restated
  against the best rule, fails here.

### Learned models on request scheduling (2026-12-23, estimated costs)

`python -m optimizer.serving.study OUT --train 120 --held-out 60 --seeds 5 --steps 4000 --seconds 90`.
Nine inputs, ten settings including the rules. Rules tuned on training traffic, models chosen
on validation traffic. Saving in price against the rule tuned on training traffic (k = 6),
mean over 60 held-out traces and five seeds, with a 95% interval over traces:

| Policy | Bursty | Long requests | Steady |
| --- | ---: | ---: | ---: |
| Always single | -8.06 ± 3.44% | 0.66 ± 1.67% | -0.90 ± 1.71% |
| Always shared | -14.07 ± 5.11% | -44.54 ± 8.15% | -55.09 ± 6.91% |
| Linear | -0.02 ± 0.03% | -0.09 ± 0.02% | -0.21 ± 0.05% |
| MLP | 0.00 ± 0.03% | 0.00 ± 0.03% | -0.04 ± 0.03% |
| GRU | 0.00 ± 0.02% | 0.00 ± 0.01% | -0.01 ± 0.01% |
| SSM, 16 states | 0.00 ± 0.03% | -0.01 ± 0.03% | -0.04 ± 0.04% |
| Knows the future | 2.59 ± 0.40% | 1.91 ± 0.37% | 1.80 ± 0.37% |

Finding: no model beats the rule, and at most 2.6% was available. H2 fails for request
scheduling under these costs: the current queue already says what matters. GRU and SSM
training stopped at the time limit (2,150 to 3,600 steps); some seeds only copied the rule.

## E5. When to guess the next token (new decision, hypotheses fixed before any data)

Chosen after request scheduling gave nothing, so the paper must present it as a second
attempt. A shared turn can hold the next position of a request and a guess for the one after
it. The guess comes from the text so far (the token that followed the last occurrence of the
same few tokens). Output stays exact: a wrong guess is discarded. With a shared turn costing c
times a single one, guessing pays when the chance of a right guess exceeds c - 1, about 0.62.
After every step the host knows whether the guess would have been right, even if unused.

- **G1** On real greedy output, choosing per step with hindsight beats the better of "always"
  and "never" by at least 5% in tokens a second.
- **G2** The history of right and wrong guesses predicts the next one better than the current
  match alone, and turns into more tokens a second on held-out text.
- **G3** The SSM beats a single running average, which is the one-state case of the same model.

Baselines: always, never, match-length rule, running average with a threshold, linear, MLP, GRU.

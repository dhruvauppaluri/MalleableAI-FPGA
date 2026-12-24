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

## E3. The same settings (card, 2026-12-23)

[Evidence](../../v2/evidence/f2-wide-20261223/card/README.md). Wide engine, Qwen shape, synthetic
weights, four layers, 128 prompt and 32 generated tokens, five runs, 26,320,000 checked words
equal. A prompt batch of two takes 24,507,430 cycles against 28,883,797 (15% fewer), with or
without the hint. The hint changes a decode step by 0.02%. One setting always wins, as in the
simulation: H1 fails on the card for the settings of one request.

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

## E4. Several requests (trace-driven, costs from the card, 2026-12-23)

The study below repeated with the card's costs (single 5.671 + 0.01973 ms a token of context,
shared 8.853 + 0.01973 ms a token of both contexts). 120 training and 30 validation traces of mildly
bursty synthetic traffic (arrival rate up to 16 times higher in a burst), and 60 held-out traces of each of
three kinds outside that range: bursts of 20 to 40 times, prompts and outputs about twice as long, and
steady arrivals. 200 requests a trace, five seeds, up to 4,000 steps or 90 s
([output](results/request-study-card-costs.txt)). Saving in price against the rule tuned on
training traffic (shared steps while at least 6 requests are present):

| Policy | Bursty | Long requests | Steady |
| --- | ---: | ---: | ---: |
| Always single | -11.36 ± 4.09% | 0.45 ± 2.00% | -0.68 ± 1.30% |
| Always shared | -12.96 ± 5.29% | -44.84 ± 7.88% | -55.01 ± 6.85% |
| Linear | 0.00 ± 0.06% | -0.02 ± 0.02% | -0.09 ± 0.06% |
| MLP | -0.01 ± 0.02% | 0.00 ± 0.01% | -0.01 ± 0.02% |
| GRU | 0.00 ± 0.01% | 0.00 ± 0.01% | 0.00 ± 0.01% |
| SSM, 16 states | 0.00 ± 0.03% | 0.00 ± 0.02% | -0.01 ± 0.03% |
| Knows the future | 2.22 ± 0.33% | 1.82 ± 0.34% | 1.68 ± 0.34% |

Finding: with measured costs too, every learned model ties the rule, and at most 2.2% was
available. H2 fails for request scheduling.

Median over the 60 traces (a model's figure is the mean of its five seeds; "first" is the time to
a first token, "gap" the time between tokens):

| Traffic | Policy | First, median | First, 95th | Gap, median | Gap, 95th |
| --- | --- | ---: | ---: | ---: | ---: |
| Bursty | Always single | 2,046 ms | 10,305 ms | 6.84 ms | 8.46 ms |
| | Always shared | 1,295 ms | 6,519 ms | 10.75 ms | 13.03 ms |
| | Rule, k = 6 | 1,677 ms | 7,168 ms | 9.74 ms | 12.43 ms |
| | SSM | 1,685 ms | 7,167 ms | 9.75 ms | 12.42 ms |
| | Knows the future | 1,672 ms | 7,181 ms | 9.11 ms | 12.06 ms |
| Steady | Rule, k = 6 | 339 ms | 2,022 ms | 6.89 ms | 8.66 ms |
| | SSM | 339 ms | 2,022 ms | 6.89 ms | 8.66 ms |

One decision on the instance's processor (NumPy, one at a time, `decide_time.py`), median: linear 7 µs,
MLP 10 µs, SSM 20 µs, GRU 66 µs. A decision is made every 50 ms, so its cost is at most 0.13%. H3 (the
SSM matches the GRU at lower cost) holds: 20 against 66 µs, 1,322 against 2,458 parameters. It has no
value here, since the rule costs nothing and does as well.

The table above states each policy's saving relative to the rule, so a fixed setting at -11.36% costs 11.36% more
than the rule. Turned round (from the same stored results, all four fixed settings), the rule's saving in price
against a fixed setting is:

| Fixed setting | Bursty | Long requests | Steady |
| --- | ---: | ---: | ---: |
| Always single | 8.54 ± 2.98% | -0.97 ± 1.71% | 0.45 ± 1.16% |
| Always shared | 9.00 ± 3.48% | 27.57 ± 4.11% | 33.44 ± 3.08% |
| One prompt and one decode position | 68.79 ± 1.83% | 64.56 ± 1.46% | 63.96 ± 1.72% |
| Prompts first | 88.14 ± 0.76% | 87.76 ± 0.84% | 86.20 ± 0.80% |
| Best fixed setting of each trace, known in hindsight | -1.18 ± 1.00% | -2.51 ± 0.89% | 0.12 ± 0.97% |

So the rule is worth 8.5% on bursty traffic and nothing on the other two kinds, and what it is worth is not having
to know beforehand which fixed setting suits the traffic.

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

### Cost of a guess (simulation, 2026-12-23)

Qwen shape, synthetic weights, one layer, fast memory; right, wrong and repeated wrong guesses.
All 22,891 checked words equal ordinary decoding. A generated position alone takes 47,473 and
48,343 cycles, a turn with a guess 77,775 to 80,165, right or wrong. Ratio about 1.63.

### Round 1 on real text (2026-12-23, cost ratio 1.63 from simulation)

297 prompts of eight kinds (code, documentation, tables, questions, stories) from Python's own
library and short topics; greedy output of Qwen3-0.6B in 16-bit floating point, up to 320
tokens, 65,839 in all. Split by source: 143 training, 70 validation, 84 held-out texts.
`python -m optimizer.serving.guess_study`, five seeds, 95% intervals over resampled texts.

| Policy | Speed over never guessing |
| --- | ---: |
| Always | 0.847 [0.815, 0.879] |
| Match length at least 5 | 1.045 [1.035, 1.056] |
| Running average | 1.045 [1.035, 1.056] |
| Running average and match length | 1.042 [1.032, 1.053] |
| Linear, last outcome and match | 1.051 [1.040, 1.062] |
| MLP | 1.041 [1.031, 1.052] |
| SSM, 16 states | 1.049 [1.038, 1.060] |
| GRU, 16 states | 1.058 [1.046, 1.070] |
| Hindsight | 1.114 [1.101, 1.126] |

SSM over running average +0.40% [0.15, 0.64], over MLP +0.76% [0.40, 1.17], over GRU
-0.86% [-1.13, -0.62]. G1 holds (11.4%). G2 holds for the GRU. G3 holds by 0.4%, which is
small, and a linear model without memory does as well as the SSM.

These held-out texts are now used up. Round 2 may use them only for development.

### Round 2, fixed before its held-out text exists

Reason: a GRU can drop its memory at once after a miss, a plain SSM can only let it fade.
Added on the strength of training and validation text only: match lengths up to 32 instead of
6, a rule on the number of right guesses in a row, and a selective SSM whose decay depends on
the input (the central element of Mamba). The final comparison runs once, on new prompts from
sources not used in round 1. Claim to test: the selective SSM beats the best rule and the best
model without memory, and matches the GRU at fewer operations.

Development on validation text (70 texts, three seeds; not evidence for the paper): match
length 1.037, right guesses in a row 1.029, running average 1.035, linear 1.041, MLP 1.037,
SSM 1.041, selective SSM 1.042, GRU 1.050, hindsight 1.106. The selective SSM adds almost
nothing to the plain one, and neither beats the linear model by more than the noise.

## E6. The SSM makes the guesses (fixed on 2026-12-23 before its data exists)

Copied guesses are right 41% of the time. With perfect guesses a turn of cost 1.63 would give
1.227 times the speed; choosing better when to use the copies gives about 1.05. So the larger
gain is in the guess. A small SSM language model on the host can read the text as it is
produced and propose the next token while the card computes the current one. Output stays exact.

- **D1** A copy-or-SSM guess, used only when its confidence is high, beats the best policy with
  copied guesses alone by at least 2% on the final texts.
- **D2** At equal parameters the SSM guesser is at least as good as a GRU guesser.
- **D3** One guess takes less host time than the card's step.

Baselines: copied guesses with every rule of E5, a table of the most frequent next token given
the last one or two tokens (same training text), a GRU of equal size. Training text: greedy
Qwen3-0.6B output on prompts from the standard library, PyTorch and general topics. Final
texts: prompts from NumPy and other topics, used once, after all choices are made.

Amendment, same day, before any E6 data was looked at: the guesser also reads the model's own
final hidden state of the newest finished position (1,024 values the card already computes)
and the token chosen from it, and predicts the token after that one. This follows known work
on draft heads (Medusa, EAGLE), which must be cited; an SSM as the draft model is also known.
What is new here can only be the fit to this accelerator and the measured gain. The host work
now lies between two steps, so D3 becomes: speeds are given with the host's time included.
A further baseline is a head without memory on the same inputs.

### Development on validation text (2026-12-23, estimated costs; not evidence for the paper)

1,946 training texts and 131 validation texts (29,901 tokens), split by source. Every guesser
trains for 3,000 steps on the same batches' sizes with the same optimiser. Turn cost 1.63 from
simulation; the host's time is not included yet. Thresholds are chosen on this same text, so
the speeds are slightly high. One seed so far (`draft_train.py`, `draft_study.py`).

| Guesser | Parameters | Right | Loss | Alone | With copied guesses |
|---|---|---|---|---|---|
| Copied guesses only | 0 | 42.6% | | 1.0262 | |
| Head without memory | 1,276,457 | 59.7% | 1.993 | 1.0792 | 1.0892 |
| GRU | 1,149,177 | 59.2% | 2.007 | 1.0786 | 1.0890 |
| SSM | 1,210,729 | 59.7% | 1.996 | 1.0778 | 1.0888 |
| Every right guess known in advance (head) | | | | 1.1472 | |

The guess is worth far more than its timing: about 1.09 against 1.05 or less for every rule and
model that only decides when to use a copied token. But the memory adds nothing. The main
model's final state already carries what the next guess needs, so the SSM, the GRU and the
head without memory are level. If this holds on the final texts, D1 is met by all three, D2 is
a tie, and the simplest guesser is the one to use.

### Costs measured on the card (2026-12-23)

Qwen3-0.6B, 28 layers, on the wide engine (build c6b). `serve-256.json`: 348 steps of two real
requests up to 256 tokens each, three runs, every checked word exact. Median of each step,
fitted by a straight line in the context n (mean of the two requests for a shared step):

| Step | Steps | Milliseconds | Largest error |
|---|---:|---|---:|
| One position | 184 | 5.671 + 0.01973 n | 0.052 |
| Two positions of one request | 74 | 8.870 + 0.03946 n | 0.050 |
| One position of each of two requests | 90 | 8.853 + 0.03946 n | 0.079 |

Two positions share the matrix work, not the attention. So a guess costs 1.56 steps at n = 0,
1.68 at 100, 1.77 at 250, and nears 2. The constant 1.63 used so far is wrong for real texts,
and the bar a guess must clear rises with the context.

One guess on the host takes 0.9 to 1.3 ms (median, 1 to 8 threads, 16,120 candidate tokens,
`host_time.py`), and it must run between two steps, since it reads the state of the last one.

Validation text again with these costs (131 texts, thresholds as a margin over the bar):

| | Host time 0 | 0.1 ms | 0.2 ms | 0.3 ms | 0.5 ms | 0.95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Copied guesses only | 1.005 | 1.005 | 1.005 | 1.005 | 1.005 | 1.005 |
| Head, with copies (two seeds) | 1.044 | 1.036 | 1.029 | 1.021 | 1.006 | 0.975 |
| GRU, with copies | 1.045 | 1.037 | 1.029 | 1.021 | 1.007 | 0.975 |
| SSM, with copies | 1.045 | 1.037 | 1.029 | 1.021 | 1.007 | 0.976 |

### Plan of the final test, fixed before any result on the final texts

208 texts, 51,599 tokens, sources not used for training or validation text (NumPy, other
topics; the topic generator's table names overlap, its prompts do not). Six saved models (three
kinds, two seeds), policies and margins from validation text, card costs above. Scored once at
host times 0, 0.2 and 0.95 ms; 0.95 is what the present host code needs, 0 is the limit of a
guesser on the card. Main comparison: tokens per second against no guesses and against copied
guesses alone, 95% intervals over sources. Expected from validation: a gain of about 4% at 0, a
loss at 0.95, and no difference between the kinds. D1 (at least 2% over copies) is judged at 0,
D2 as SSM against GRU, D3 at 0.95.

### Final test (2026-12-23, scored once; trace-driven with the card's costs)

208 texts, 51,391 scored tokens. Gain in tokens per second over no guesses (91.6 tokens/s), 95%
interval over sources, both seeds (`results/guess-final-host-*.txt`):

| Policy | Host time 0 | 0.2 ms | 0.95 ms |
|---|---|---|---|
| Copied guesses only (no host time) | +1.11% [0.70, 1.60] | same | same |
| Head, with copies | +3.17 and +3.18% | +1.50 and +1.53% | -3.49 and -3.64% |
| GRU, with copies | +3.14 and +3.44% | +1.57 and +1.86% | -3.56 and -3.25% |
| SSM, with copies | +3.13 and +3.41% | +1.48 and +1.77% | -3.57 and -3.36% |

Mean of the seeds, difference between policies:

| Comparison | Host time 0 | 0.2 ms | 0.95 ms |
|---|---|---|---|
| SSM over copies alone | +2.14% [1.70, 2.74] | +0.51% [0.10, 1.09] | -4.53% [-5.07, -3.88] |
| GRU over copies alone | +2.15% [1.72, 2.75] | +0.60% [0.19, 1.16] | -4.47% [-4.99, -3.84] |
| Head over copies alone | +2.04% [1.61, 2.65] | +0.40% [-0.02, 1.00] | -4.62% [-5.17, -3.98] |
| SSM over GRU | -0.02% [-0.10, 0.06] | -0.08% [-0.17, -0.01] | -0.06% [-0.15, 0.02] |
| SSM over head | +0.10% [0.01, 0.17] | +0.11% [0.02, 0.20] | +0.10% [0.01, 0.21] |

By kind of text at host time 0, SSM (seed 0): JSON +9.0%, code edits +4.6%, new code +2.9%, code
explanations +2.6%, stories +1.8%, corrections +1.4%, summaries +1.1%, open questions 0.0%.

- **D1** holds only if the guess costs no time: 2.1% over copies, with 2% inside the interval.
- **D2** is a tie. The SSM is level with the GRU, and 0.1% over a head without memory.
- **D3** fails in practice. The step is longer than a guess, but the guess must run between two
  steps, and at the measured 0.95 ms every learned guesser loses 3 to 4% against no guesses.

The final texts are used up.

### Check on the card (2026-12-23)

Eight prompts of the final set, the first of each kind with at least 160 output tokens and a prompt of at most
256, none in the training text. 160 tokens generated by the integer model on the card, three runs,
1,839,914,325 checked words equal. Guesses from seed 0 with the settings for host time 0, computed in
advance, so the host's time is not included. Decode speed in tokens/s:

| Prompt | Prompt tokens | None | Copies | Head | GRU | SSM | SSM guesses right / wrong |
|---|---:|---:|---:|---:|---:|---:|---|
| Code edit | 100 | 108.8 | 108.8 | 114.0 | 113.9 | 114.0 | 32 / 2 |
| Code explanation | 133 | 101.6 | 103.0 | 102.6 | 105.2 | 103.0 | 41 / 11 |
| Correction | 243 | 83.3 | 82.0 | 83.1 | 82.5 | 82.5 | 21 / 8 |
| New code | 23 | 130.3 | 130.3 | 138.5 | 138.8 | 137.4 | 35 / 5 |
| Open question | 16 | 132.3 | 132.3 | 130.7 | 130.8 | 132.7 | 14 / 7 |
| Story | 23 | 130.3 | 130.3 | 139.1 | 136.6 | 136.8 | 32 / 5 |
| Summary | 151 | 98.1 | 98.1 | 98.1 | 99.9 | 99.7 | 33 / 7 |
| To JSON | 170 | 94.6 | 94.6 | 103.6 | 101.9 | 103.5 | 68 / 3 |
| All | | 107.1 | 107.0 | 110.4 | 110.5 | 110.5 | |
| Gain | | | -0.07% | +3.09% | +3.20% | +3.17% | |

95% intervals over the eight prompts: copies [-0.68, 0.55], head [0.75, 5.87], GRU [1.05, 5.38], SSM [1.04,
5.74]. The fitted lines predict the decode time of each of the 40 programs within 0.3%. The card
confirms the trace-driven gain at host time 0 (3.1 to 3.4%) and the tie between the kinds.

Long run on the card, the same day: 672 prompt and 64 generated tokens, three runs, 126,617,760 checked words
equal. The lines fitted on contexts up to 255 predict the 64 one-position steps at 672 to 735 within 0.06% and the
336 two-position steps from 0 to 670 within 0.8%. The final test used the lines up to 743 tokens; about 30% of its
tokens lie beyond 331. This run supports the costs used there.

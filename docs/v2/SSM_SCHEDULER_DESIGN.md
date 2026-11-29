# Temporal scheduler design

Status is gated on a complete RTL transformer path and replayable hardware
telemetry. The in-sample frozen linear fit cannot adjudicate scheduling
value. Retain the existing linear model and measure deterministic
fixed/roofline/static/greedy/offline and feedback-threshold policies first.

At each operator or tile boundary collect the cycle, phase, shapes, current
configuration, per-bank state, queues, AXI outstanding count, recent stalls
and completions, utilization, FIFO occupancy, prefetch lead, bandwidth
estimate, and measured transition cost. Record availability timestamps and
use only events known at the boundary. Replay each candidate from the same
hardware snapshot and congestion sequence to label latency and regret.
Use seeded queue-based burst congestion plus shape, context, batch, and
architecture variation. Hold out whole workloads and memory regimes.

Train the linear baseline, stateless and history MLPs, tiny GRU, and small
diagonal SSM on the same observations and labels. Constrain recurrence poles
inside the unit circle. Measure fixed-point drift, saturation, ranking,
tail errors, policy regret, and prediction-time cost. The host policy keeps
per-stream hidden state and applies legal choices with hysteresis, decision
caching and deterministic failure fallback. Device-side exploration is
conditional on stable host-side speedup inclusive of overhead. Compare
hardware against a lookup table or decision tree by DSP, RAM, latency, and
Fmax. No training or policy speedup measurement has been performed on the
integrated V2 target.

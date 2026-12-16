# Sequence state engine and HBM lanes — simulated evidence (2026-12-15)

All figures are RTL simulator cycles against the testbench's memory model (`sim/v2_axi_top_tb.sv`). They are not F2 clock rates, bandwidths or tokens per second. Each row was bit-exact against the ADR-0012 reference: every observed tensor, logit, token and KV word.

Reproduce:

```sh
python3 sim/benchmark_seq_lanes.py docs/v2/evidence/seq-engine-20261215/lanes.json
python3 sim/benchmark_seq_lanes.py docs/v2/evidence/seq-engine-20261215/lanes_rate4.json --lane-rate 4 --modes seq
```

The workload is a synthetic decoder (d = 16, two layers, head_dim 8, two KV heads) with a 40-token prompt and 8 decoded tokens, fused weight streaming, and 4-token prefill batches. The decode rows below average the 8 decoded tokens, at positions 40–47.

## KV path (one lane)

| KV path | Stall mode | Decode cycles per token | Narrow reads per token (bytes) |
|---|---:|---:|---:|
| Staged through scratch (before) | 0 | 7,058 | 12,704 at the last step, growing 256 per position |
| Sequence state engine | 0 | 4,266 | 416, constant |
| Staged through scratch (before) | 3 (congested) | 13,896 | 12,704 |
| Sequence state engine | 3 (congested) | 4,743 | 416 |

## Lanes

With lanes that deliver a beat every cycle (`lanes.json`), 2–8 lanes do not reduce cycles at this size (4,266 → 4,507 at 8 lanes, nominal). Both consumers are already at their limit: `stream_gemv` takes 32 bytes per cycle, and attention takes `ATT_LANES` words per cycle. Small stripes (256 bytes) also shorten bursts.

With lanes limited to one beat every 4 cycles (`lanes_rate4.json`, a pseudo-channel slower than the compute-side stream):

| Lanes | Decode cycles per token, nominal | Congested |
|---:|---:|---:|
| 1 | 5,508 | 6,682 |
| 2 | 4,760 | 5,430 |
| 4 | 4,724 | 5,237 |
| 8 | 4,868 | 5,386 |

The conclusion for F2: lanes pay off when one lane is slower than the consumer. That is the case for a 256-bit pseudo-channel at up to 450 MHz (about 14.4 GB/s) feeding a 512-bit stream at 250 MHz (16 GB/s), and for anything wider. Widening the consumers (`STREAM_BYTES` 64, more attention lanes) comes before adding lanes.

Source commit and tool versions are inside each JSON file. Both runs used the RTL of 88c5012. `lanes_rate4.json` also used the testbench's `+lane_rate` option, which was committed afterwards in ba33168 together with the study script; the RTL is identical.

# 32 · Timing iteration 3b: pipelined attention scores

All timing numbers are **post-synthesis estimates** (Vivado 2025.2, VU47P,
out-of-context, 4 ns target, no placement). None is post-route or a board result.

## Path

`scaled_transform/pair_index` selected `dot_sum[even_q]`/`dot_sum[odd_q]` (8-way, 96-bit),
rounded them to Q16, multiplied by the constant `ATT_SCALE` (a DSP cascade), rounded the
96-bit product by 2^30, then compared it with `peak[q]` (another 8-way mux) and wrote the
score banks, all in one cycle (-4.61 ns, 768 endpoints, 50 logic levels after
[iteration 2](31-timing-region.md)).

## Change

`rtl/controller/v2_scaled_ops.sv`: three register stages: the selected pair's Q16
scores, their products with the scale, then the rounded scores, which are written to
the score banks and compared with the running peak. The stage registers carry the bank
address, the query pair, the odd-query enable and the first-key flag. Stage three handles
scores in the order `ATT_SCORE` produced them, so each peak sees the same sequence as
before. Clearing `dot_sum` stays in `ATT_SCORE`. Nothing reads the banks or the peaks
before `ATT_LOAD`, and a new `ATT_DRAIN` state empties the pipeline before it (two extra
cycles per attention command). `reset` or `abort` clears the pipeline.

## Result

| Check | Result |
|---|---|
| `make test-v2-arith test-v2-scaled-decoder` | 27 PASS |
| `make -j3 test-rtl` | exit 0, 213 PASS, the same checks as before; only simulated cycle counts move |
| `make test-host PYTHON=.venv/bin/python`, `make lint synth`, `make synth-v2-axi` | pass |
| Vivado baseline config ([iter3b-score](../evidence/f2-qwen-20261218/iter3b-score/)) | WNS -4.846 to **-4.277 ns**; total violation -85,031 to -71,378 ns |

The score family no longer appears among the worst paths. The worst family is now
the sequence engine's block-table path (`borrowed` → `state_beat`, -4.28 ns), which
iteration 3a addresses.

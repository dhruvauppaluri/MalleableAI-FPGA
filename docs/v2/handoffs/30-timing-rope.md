# 30 · Timing iteration 1: pipelined vector RoPE

Stage 1 hardware bring-up on the F2 instance (Vivado 2025.2, `xcvu47p-fsvh2892-2-e`,
out-of-context, 4 ns target). All timing numbers below are **post-synthesis
estimates** with no placement; they are not post-route results and say nothing
about board throughput.

## Starting point (commit e5c8634)

| Run | LUTs | FFs | BRAM tiles | DSP | WNS |
|---|---:|---:|---:|---:|---:|
| [baseline](../evidence/f2-baseline-20261218/) | 73,876 | 28,585 | 792.5 | 572 | -7.203 ns |
| [hier](../evidence/f2-hier-20261218/) (`-flatten none`) | 74,080 | 28,968 | 792.5 | 572 | -6.814 ns |
| 2026-12-03 baseline, for comparison | 104,003 | 9,959 | 16 | 229 | -11.841 ns |

Registered scratch reads (M3b) moved the scratch into block RAM as planned and removed
the double-read path. The worst baseline path then ran from a scratch BRAM read
through the vector RoPE rotation (two 32x32 products, a 72-bit add and the Q30
rounding) into the write mask, the DMA write grant and the scratch write stage.

## Change

`rtl/controller/v2_scaled_ops.sv`, vector builds only (`ROT > 1`): the rotation is
three register stages (operands, products, rounded value and overflow flag). Stage
three drives the write port with a matching delayed address, and a new
`ROPE_DRAIN` state empties the pipeline before `done`. A fault in stage three ends
the command exactly as before. Scalar builds keep the two-cycle sequence.

The delay cannot change a value because the decoder runs RoPE in place or into a
disjoint range, so no group reads a word an earlier group writes. A simulation-only
`$fatal` rejects a partially overlapping destination.

## Result

| Check | Result |
|---|---|
| `make test-v2-arith test-v2-vector-outputs` | 25 PASS |
| `make -j3 test-rtl` | 213 PASS, exit 0; the same 213 checks as before the change. Only simulated cycle counts moved (for example grouped queries G=2: 116,896 to 117,265 cycles) |
| `make verify` parts | `test-rtl` above; `make test-host PYTHON=.venv/bin/python` 149 OK (CI's venv: CPU torch, `.[llm,ide,test]`); `make lint synth` exit 0 |
| Vivado baseline config ([iter1-rope](../evidence/f2-qwen-20261218/iter1-rope/)) | WNS -7.203 to **-5.041 ns**; LUTs 73,876 to 83,549, DSP 572 to 580 |
| Vivado hier config | WNS -6.814 to **-6.160 ns** |

## Next

With exact hierarchy (`-flatten none`) the worst family (2,112 endpoints, -6.16 ns)
is the sequence-engine legality cone: per-layer descriptor LUTRAM, the 64-bit
`region_bytes = head_stride * kv_heads` multiply, `append_legal`/`attend_legal`,
then `seq_attend_start`, the scaled unit's first read address and the scratch BRAM
address. Iteration 2 moves the region bounds out of the dispatch cycle. See
[the Qwen3-size evidence](../evidence/f2-qwen-20261218/README.md) for the
remaining families.

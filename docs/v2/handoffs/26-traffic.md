# 26 · What residual correction costs on Qwen3-0.6B

Both simulations used the same Verilator executable, stall mode 3,
four prompt IDs (151643, 9707, 11, 1879), one feedback step, 28 layers,
compact tied output, four vector lanes and 128-byte stream beats.
Each matched 5,288,030 words against its own arithmetic reference.
The corrected run reused the saved four-position fixture and reproduced
[the previous counters](../evidence/grouped-queries/qwen.txt).
The comparison fixture was generated from the same checkpoint revision.
No quality evaluation was repeated.

| Path | Weight bytes per batch | Four-position cycles | One feedback position, cycles |
|---|---:|---:|---:|
| [Single projection](../evidence/projection-traffic/base.txt) | 597,968,384 | 17,175,518 | 9,122,581 |
| [Corrected](../evidence/projection-traffic/corrected.txt) | 1,481,524,736 | 28,341,211 | 18,748,377 |

Correction adds 883,556,352 streamed bytes per batch. It uses 2.48 times
the weight traffic and 2.06 times the decode cycles. Each batch streamed
its weights once per scheduled product regardless of the number of prompt
positions. The three internal products include two reads of the main
weight image. The vocabulary head remains single-pass. Both variants
used 26,880 sequence read beats and 8,960 writes overall. The smaller
cycle count cannot qualify the single projection for use. Only the
[corrected path](../evidence/qwen3-correction/README.md) passed validation.

## Reproduction

Set QWEN_CHECKPOINT to the local c1899de289a04d12100db370d81485cdf75e47ca
snapshot. Use a fresh build directory with room for both fixtures.

```sh
set -eu
dir=build/traffic-repro
tb=$dir/wide_full/Vv2_axi_top_tb
make BUILD_DIR="$dir" "$tb"
for name in base corrected; do
  set --
  if [ "$name" = corrected ]; then set -- --corrected; fi
  .venv/bin/python -m sim.qwen_checkpoint "$dir/$name" "$QWEN_CHECKPOINT" \
    --layers 28 --four --stream-bytes 128 --compact-tied "$@"
  .venv/bin/python sim/checked_rtl.py "$tb" +decoder="$dir/$name" +stall_mode=3 +weight_trace
done
```

This is a short simulation. Neither board throughput nor sustained long-context
performance can be inferred from these runs.

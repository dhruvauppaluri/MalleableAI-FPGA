# 07 · Exact reciprocal pipeline

Packing, RMS output, SwiGLU and attention output now use a normalized
reciprocal and a single exact correction. RMS mean still uses div_seq.
The [bound](../SCALED_INTEGER_CONTRACT.md#exact-variable-divisor-pipeline)
covers all seed buckets and quotient widths. The [five shapes](../evidence/reciprocal-pipe/unit.txt)
passed 92,847 checked outputs including overflow, bubbles, tags and flush.
Host tests passed 131 cases. Product arithmetic faults and signed
boundaries passed. Yosys checked six configurations with the existing
loop-variable latch warnings. Vivado timing and DSP use remain unknown.

On the same synthetic seq_long_kv2 image with four vector lanes and
stall mode 3, [restoring division](../evidence/reciprocal-pipe/restoring.txt)
took 182,250 cycles and [reciprocal division](../evidence/reciprocal-pipe/reciprocal.txt)
took 171,463. Both matched 4,656 reference words across 18 synchronization
points at 9,408 sequence reads and 384 writes. The 5.92% reduction applies
only to that fixture.

Run these commands at a124b8e and this commit with separate build directories
to compare the TOKEN records. The arithmetic unit target is new here.

```sh
make test-v2-reciprocal-pipe PYTHON=.venv/bin/python
make test-v2-seq BUILD_DIR=build/check PYTHON=.venv/bin/python
build/check/scaled_checkpoint/Vv2_axi_top_tb +decoder=build/check/seq_long_kv2 +stall_mode=3
```

The full RTL regression and real checkpoint run are pending separately.
Next share each reciprocal across vector lanes and verify precise faults
within a partial write. Keep timing and resource checks open until Vivado.

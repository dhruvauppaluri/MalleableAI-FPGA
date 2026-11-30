# Evidence: weight streaming, gather and telemetry (2026-11-30)

Every number here is a simulator result. No clock is assumed and nothing
was run on an FPGA. Tool versions are in `toolchain.txt`.

| File | What it shows |
| --- | --- |
| `results.json` | Staged GEMV, `STREAM_GEMV`, fused `STREAM_GEMV_Q16` and 4-token prefill batching on the Stories260K shape (synthetic weights), 8 prompt + 4 decode tokens, `stall_mode` 0 and 3, Verilator, 4 vector lanes. `lane_sweep` repeats the batched fused mode at 1 and 8 lanes. Every mode passes the bit-exact token/logit checks. Hardware counters are read back through `COUNTER_SNAPSHOT` per sync point, and source hashes are included. |
| `make-test-rtl.log` | The full `make test-rtl` suite (Icarus 12): legacy dense, V2 AXI, decoder, scaled decoder, streaming directed tests and streamed decoder fixtures. |
| `make-lint-synth.log`, `synthesis-summary.txt` | `make lint synth synth-v2-axi` on Yosys 0.33 / Verilator 5.020. This is structural synthesis, not technology mapping. |
| `replay/` | The archived Stories260K fixtures in `../scaled-integration/*-prompt-runner/` replayed on the current RTL, bit-exact at `stall_mode` 0 and 3. |

Reproduce:

```sh
make test-rtl PYTHON=python3
make build/scaled_checkpoint/Vv2_axi_top_tb
make build/scaled_vl1/Vv2_axi_top_tb build/scaled_vl8/Vv2_axi_top_tb
PYTHONPATH=. python3 sim/benchmark_stream.py build/scaled_checkpoint/Vv2_axi_top_tb results.json \
  --prompt 1,7,11,23,5,9,31,2 --lanes 1=build/scaled_vl1/Vv2_axi_top_tb 8=build/scaled_vl8/Vv2_axi_top_tb
```

Caveats:
- The wide-port testbench model has a fixed 12-cycle latency, 4
  outstanding bursts on the DUT side and its own LFSR stall pattern. The
  `stall_mode=3` comparison is therefore between two different stall
  models and is not an HBM measurement.
- `host_wait_cycles` is zero because the testbench issues commands back
  to back.

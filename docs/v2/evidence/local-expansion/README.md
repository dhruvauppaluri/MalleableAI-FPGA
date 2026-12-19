# V2 local verification · 2026-12-16

## Decoder tests on real Qwen3-0.6B weights

The full run matched **5,288,030 words**, including every logit and all
recorded KV and intermediate values. Both rows below use the checkpoint
whose SHA-256 appears in [validation.json](../qwen3-correction/validation.json).
The prompt IDs were 151643, 9707, 11 and 1879. One feedback position
followed. The testbench counts two SYNCs, one per batch. These short
tests verify integer equivalence. The [quality result](../qwen3-correction/README.md)
comes from an earlier, separate host validation. No consumed data was rescored.

| Layers | Stream bytes | Scratch words | Image words | Compared words | Prefill cycles | Feedback cycles |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 32 | 65,523 | 94,977,110 | 1,093,840 | 13,396,654 | 11,192,326 |
| 28 | 128 | 65,427 | 304,342,500 | 5,288,030 | 31,722,553 | 19,593,461 |

The correction mode reuses scratch after QKV projection. Residual addition
replaces the first operand after a synchronous read, keeping four positions
within 65,536 words. A single INT8 head supplies the projection and the
gather. Lookup also needs a correction record with 1,024 signed bytes and
one 32-bit multiplier per row. Compared with an independent 4,096-byte
Q16 row, the saving is 3,068 bytes × 151,936 rows = 466,139,648 bytes
before alignment. The compiler rejects corrections outside INT8. This
format is lossless for this checkpoint and optional for other models.

## Controlled stream-width experiment

Same one-layer synthetic Qwen geometry, four prompt tokens, one feedback
token, 32 vocabulary rows, corrected projections, stall mode 3. All
173,005 words matched at every width. The table uses simulated cycle
counters. The simulated bus width changes with compute width. The rows
do not establish achievable FPGA frequency, bandwidth or throughput.

| Stream bytes | Prefill cycles | Feedback cycles |
|---:|---:|---:|
| 32 | 2,555,934 | 2,121,981 |
| 64 | 1,564,748 | 1,132,873 |
| 128 | 1,069,281 | 639,891 |

At 32 bytes, paired GQA reduced sequence reads from 7,680 to 3,840 beats
with writes unchanged at 1,280. The command ring test fetched 561 commands
from a separate simulated HBM port through a 64-slot ring, with 2 SYNC
signals and 567 host-wait cycles. This includes the completion bubbles.
The ring drives the decoder's existing handshake. A board wrapper still
needs to connect the memory port and host registers.

The FULL attention path matched at lengths 8,191/8,192, 16,383/16,384
and 32,767/32,768 using eight-component heads. A 16K mismatch exposed
overflow of the old probability sum. Both sums and the divider now scale
with SCORE_WORDS. These are boundary tests of individual attention
commands, not full long-text model runs. Staged attention retains 4K.

## Standalone experiments

* The page manager passed 28,659 operations against a Python oracle for
  full and sliding histories. It uses four sequence slots, 64 host-seeded
  page IDs, eight tokens per page, and up to eight staged appends. The
  tests covered prefix sharing, rollback, spill and restore, write errors
  and 2,441 prefetch reads. A demand after prefetch must hit without a
  memory transaction. The block ports use simulated HBM and DDR stores.
  Decoder addressing, arbitration and actual MLP overlap remain separate.
* The four-lane reciprocal pipeline matched 40,960 unsigned quotients
  over five width combinations, including overflow and flush tests.
  The decoder retains its original division pipelines. Per-vector setup
  cost and changing sigmoid divisors need separate evaluation.
* The proposed expert selector matched 2,048 IDs, exponential indices and
  expert base addresses over 512 cases. The product still rejects indirect
  routing. Expert streaming and model qualification remain open.
* Three-tap convolution and one DeltaNet value column in both state formats
  matched the integer oracle for 512 synthetic steps with discarded updates.
  [State errors](state.json) compare the host pilot with FP32 for 1,024
  synthetic steps. No LFM2 or Qwen3.5 checkpoint was available. Neither
  state candidate is enabled as a production arithmetic contract.

## Reproduction

Run from the repository root with the Python environment and the local
Qwen3-0.6B checkpoint directory in QWEN_CHECKPOINT. Use separate build
directories for parallel runs. No quality data is needed for these tests.

```sh
make test-host PYTHON=.venv/bin/python
make -j3 test-rtl PYTHON=.venv/bin/python
make -j2 test-v2-local PYTHON=.venv/bin/python
make test-v2-qwen-checkpoint PYTHON=.venv/bin/python QWEN_FLAGS="--corrected --compact-tied --four"
make test-v2-qwen-wide PYTHON=.venv/bin/python
make formal-v2-dma synth-v2-axi
PYTHONPATH=. .venv/bin/python sim/state_pilot.py
```

The Yosys checks are structural and bounded. Loop-variable latch warnings
remain in the top and scaled operations. Neither placement nor board
measurements are available. The Tcl parameter selection was checked with
tclsh only. Vivado was not run.

Verification files include [decoder measurements](measurements.txt),
[fixture sizes and hashes](fixtures.txt), [host and SAT results](checks.txt),
[RTL regression](regression.txt) and [additional local tests](local.txt).
Fixture sizes are hexadecimal command count, external words, comparison
count and scratch words. The main RTL regression and the additional
component targets ran separately before the latter were included in
test-rtl. Counts from the two logs should not be combined as unique tests.

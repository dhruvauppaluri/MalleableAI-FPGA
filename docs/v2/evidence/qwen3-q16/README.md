# Qwen3-0.6B V2 baseline · 2026-12-16

**The checkpoint runs through all 28 layers in RTL. The Q16 quality gate failed.**
Treat the configuration as experimental. These runs use local simulation.
No device throughput or timing measurement follows from them.

## Differential tests

| Fixture | Prompt positions | Greedy feedback positions | Words matched |
|---|---:|---:|---:|
| Synthetic 1,024 hidden, 2,048 attention, 3,072 MLP | 4 | 1 | 173,005 |
| Synthetic 65,539-row vocabulary, 32-bit feedback | 4 | 1 | 328,770 |
| Synthetic 262,144-row vocabulary, equal maxima across tiles | 4 | 1 | 1,311,795 |
| Real weights, first two layers and full head | 2 | 1 | 656,304 |
| Real weights, all 28 layers and full head | 2 | 1 | 3,172,818 |

Both synthetic vocabulary fixtures select row 65,536 at the end of
prefill and again after feedback. The larger one ties it with row 262,142.
The 256-component head sweep separately checks four decoder combinations
and 210 arithmetic cases. It does not qualify a Gemma or hybrid checkpoint.

The real fixture uses prompt IDs 151643 and 9707, 16 query heads, eight KV
heads, dimension 128, shared Q/K gains, and all 151,936 vocabulary rows.
The testbench counts SYNC boundaries. It reports two steps because the
two prompt positions share a prefill batch. Checks include packed projection
inputs, activation steps, restored Q16 values, attention contexts, residuals,
KV words, every logit and token IDs. Fused projections do not expose raw
accumulators. The 28-layer image uses 308,317,398 external words, 65,517
scratch words and 7,835 commands. The full decoder selected token 9707 at both synchronization boundaries.
The top has room for 32 sequence layers.
The compiler reserves four prefill slots. The full fixture exercises two of them.

The tied head comes from the same source tensor as the embedding. Current
hardware reads separate physical formats. The model still reads KV history
twice per KV head. The two remaining optimizations require independent tests.

## Quality

The four original passages in [fresh.txt](fresh.txt) were frozen by SHA-256
before scoring. **Consumed. Do not reuse for evaluation or calibration.**
The float reference is the local Transformers model with FP32 operations
and eager attention. Each passage starts with an empty cache. Both paths
receive identical token IDs, with no special tokens added. All tokens after
the first in each passage contribute one prediction.

| Metric | Result | Requirement |
|---|---:|---:|
| Matching next-token predictions | 108 / 129 (83.72%) | ≥ 90% |
| Mean negative log likelihood, float | 3.56128 | Reference |
| Mean negative log likelihood, Q16 | 3.67599 | ≤ 3.73934 |
| Relative increase | 3.22% | ≤ 5% |

The sample is below the 1,024-target release minimum. It cannot qualify a
release. [result.json](result.json) records exact measurements, input and
source hashes and package versions. The later addition of dimension 256
changed the validator's source hash. It leaves the dimension-128 arithmetic
unchanged. No consumed benchmark or historical held-out split was used.

## Where the predictions diverged

[development.json](development.json) compares float and Q16 activations on
a separate prompt, stopping at its first disagreement. Position zero has a
single key, so attention probability is one. Layer indices start at zero.
Relative L2 error first exceeded 10% at layer 1 SwiGLU (10.37%). It reached
39.84% at the output of layer 27. This threshold is diagnostic only.

[prefix.json](prefix.json) uses the same first development token. Each
row substitutes a saved integer prefix and runs the rest in float. Margin
means the logit of float winner 15846 minus the logit of Q16 winner 1479.
A third token can win even when this difference is positive.

- The first change in winner occurs after layer 2. With the integer prefix
  through layer 1, substituting the layer 2 down projection alone changes
  the winner from 15846 to 38297. The earlier sites tested individually
  keep 15846.
- With the integer prefix through layer 26, substituting the layer 27
  SwiGLU output reproduces token 1479. Running the final normalization
  and head in float after layer 27 also yields 1479. The margin changes
  from −3.336 to −3.341 when both remaining stages use the integer path.

These interventions narrow the search on one token. They do not establish
a corpus-wide cause. Investigate activation range and packing error in
these two MLPs on separate calibration examples before changing formats.

## Local reproduction

Use Python 3.12 with the repository's test, ide and llm extras installed.
Set QWEN_CHECKPOINT to a local directory containing config.json,
model.safetensors and tokenizer.json matching the hashes in result.json.
Run from the repository root. Checkpoint fixtures use several GB of disk.

```sh
make test-host PYTHON=.venv/bin/python
make test-rtl test-v2-qwen-shapes PYTHON=.venv/bin/python
make test-v2-qwen-checkpoint PYTHON=.venv/bin/python QWEN_CHECKPOINT="$QWEN_CHECKPOINT"
make test-v2-qwen-full PYTHON=.venv/bin/python QWEN_CHECKPOINT="$QWEN_CHECKPOINT"
make formal-v2-dma synth-v2-axi
```

For future quality checks, sim/qwen_quality.py takes the checkpoint directory,
a new text file with one document per line, a new output path and the
precommitted split digest via --sha256. The diagnostic scripts are
sim/qwen_trace.py and sim/qwen_prefix_probe.py.

## Verification limits

The lane SAT checks cover ten cycles. The fabric uses one representative
lane, four grant slots and an independent owner queue. The striped reader
uses two lanes, aligned global traffic, one outstanding burst per lane and
address-tagged responses. The adapter checks paired data, read burst
boundaries and readiness with a ready downstream consumer. These reduced
models do not prove liveness, full-width multi-outstanding traffic, CDC or
write ordering. The original word DMA check spans 16 cycles. Yosys structural checks
report latch warnings on procedural loop variables, including wl and vl.
The checks do not estimate timing.

The Vivado entry point is tools/f2/qwen_ooc.tcl. It selects the 65,536-word
scratch configuration, 4,096 scores and 28 layer descriptors. Only Tcl
argument handling and source resolution were checked locally. Vivado
synthesis, F2 integration and board measurements remain open.

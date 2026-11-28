# V2 project state

Last updated: 2026-11-28 (America/Los_Angeles).

## Mission

Build the unified, runtime-adaptive transformer accelerator. Not the dedicated
Qwen accelerator.

## Current source

- Branch: `cursor/v2-phase0-unified-fabric-b45c`
- V1 freeze: tag `v1-four-personality-baseline` (`d5069b3`)
- Package version: 2.0.0

## Now in tree

- Compiler/optimizer, dense kind-7 fabric, vector + streaming attention RTL
- Integer SwiGLU (16-bin Q8 sigmoid, not IEEE)
- Frozen-tape DMA ping-pong projection (`compiler/tape_overlap.py`)
- DIM=64 LUT-vs-float softmax gap (host)
- OpenTPU runtime masks: **documented fail** (ADR-0010)
- Tests: `make test-rtl` (incl. SwiGLU), `tests/test_v2*.py`

## Limitations

- Tape overlap is an analytical projection, not a new Verilator run
- LUT softmax error is host-measured; DIM=8 Icarus TB is still the RTL check
- No on-chip MLP policy, no new LLM quality runs, no board tokens/s

## Next

KV-cache banks on the dense path; feed tape-derived fill/compute into the
scheduler as optional labels; still no held-out/LFM reruns.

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

- `compiler/`, `optimizer/`, dense runtime fabric (kind 7)
- Vector RTL: residual, RoPE, integer RMSNorm
- Streaming attention with shift-LUT online softmax (not IEEE-754)
- Per-block scale accumulator
- DMA double-buffer overlap (Icarus 4×8/8: serial 73, ping-pong 46, overlap 27)
- Tests: `make test-rtl`, `tests/test_v2.py`, `tests/test_v2_datapath.py`

## Limitations

- OpenTPU personalities still rebuild Verilator
- No on-chip MLP, no new LLM quality runs, no board tokens/s
- Attention TB is DIM=8 / 6 tokens

## Next

Drive DMA overlap from real AXI beats; longer-context attention vs float
softmax (report LUT error); OpenTPU single-image masks or a documented fail.

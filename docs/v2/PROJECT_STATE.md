# V2 project state

Last updated: 2026-11-28 (America/Los_Angeles).

## Mission

MalleableAI-FPGA V2 is a runtime-adaptive transformer inference accelerator
with a later ML scheduling loop. It is not the dedicated Qwen accelerator.

## Current source

- Working branch: `cursor/v2-phase0-unified-fabric-b45c`
- V1 freeze: tag `v1-four-personality-baseline` =
  `d5069b35ba9790c08e7fdf776336c1de4fa9ec76`

## Completed this session

- Phase 0 audit of RTL, personalities, OpenTPU, compiler, AXI, quantization,
  tests, Quartus, and published benchmarks.
- Phase 1 start: dense `malleable_accelerator_top` pending-lane commits at
  layer boundaries (kinds 6/7). Icarus runtime bench PASS. Dense host lane
  tests PASS.

## Not done

- OpenTPU single-image runtime column/lane masking
- DMA/double-buffer performance work
- Transformer-specific Malleable engines
- Learned cost model / on-chip MLP
- Physical FPGA of the unified top
- Any new LLM quality or held-out run

## Worker / evidence rules

No heavy LLM jobs are authorized by this V2 start. Do not rerun consumed
held-out or LFM’s ten benchmarks. Do not merge to `main` automatically.

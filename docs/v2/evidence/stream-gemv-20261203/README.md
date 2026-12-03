# Evidence: stream_gemv restructure for FPGA mapping (M2, 2026-12-03)

Simulator and Yosys results only; nothing here is a Vivado result.

| File | What it shows |
| --- | --- |
| `memories.txt` | The memories Yosys infers in `stream_gemv`: 32 activation memories, each 128x32 with one read and one write port (previously four 128x256 memories written at dynamic sub-word offsets, which Vivado built from 1,024 one-bit-wide RAMB18s). A tool should map each to one RAMB18, about 32 in total. |
| `yosys-proxy.txt` | Yosys `synth_xilinx -family xcup` on `stream_gemv` alone, before and after. LUTs drop from about 9.5k to about 4.8k and LUTRAM disappears. This is a trend only: Vivado places RAM and DSPs differently. |
| `results.json` | Decoder benchmark on the new RTL (Stories260K shape, 8-token prompt, 4 decoded tokens). |
| `make-test-rtl.log`, `make-lint-synth.log`, `synthesis-summary.txt` | Full `make test-rtl` (53 PASS lines), lint and structural synthesis. |
| `replay/` | The archived Stories260K fixtures replayed bit-exactly at `stall_mode` 0 and 3. |

What changed in `rtl/compute/stream_gemv.sv`:
- Per-(token, word) 32-bit memories with their own write enable.
- Explicit registered 8x8 multipliers (`use_dsp`) and a registered two-level adder tree.
- The scale restoration is a four-stage registered pipeline; token output addresses are precomputed.
- Result queue depth 8, with queue space accounted for every pipeline stage.
- A simulation-only guard (`ifndef SYNTHESIS`) fails on any true result-queue overflow.

Cost: decode 29,067 -> 29,283 cycles/token (+0.7%), time to first token 144,622 -> 144,852 (+0.2%).

Tests added (all in `make test-v2-stream`): a shape sweep (single-beat rows with four tokens, tails,
partial scale groups, 1-4 tokens, each with and without stalls), extreme scales and steps up to
2^31 - 1, and invalid scale metadata. Eleven injected mutants were caught across M1 and M2.

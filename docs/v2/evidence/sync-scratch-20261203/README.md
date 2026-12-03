# Synchronous (block RAM) scratch reads and a registered write port (M3b)

Driven by the Vivado re-run of 2026-12-03 ([f2-baseline-20261203](../f2-baseline-20261203/)):
the worst path (-11.8 ns at 250 MHz) chained two combinational scratch reads into
a scratch write enable.

Change: every product reader (scaled vector unit, stream_gemv loads, DMA_STORE,
DMA_GATHER index, argmax) presents its read address one cycle before it consumes
the data. The product build (LEGACY_OPS=0) instantiates scratch with registered
reads (`ram_style="block"`); the regression build keeps LUTRAM for the legacy
operations and registers the data for the product readers. Both builds register
the write port, with forwarding so the stage is invisible (read-first contract:
a write in cycle t is visible to reads presented from t+1).

Verification: `make test-rtl`, `test-v2-lanes`, `test-v2-stream`, lint, Yosys
synth pass; all decoder fixtures bit-exact at stall modes 0 and 3, lanes 1/4/8,
including random extreme-value and 100-2049-key attention fixtures.
`test-scratch-mem` checks all four (sync read, write stage) modes; disabling the
forwarding path is caught. The DMA formal proof passes with a synchronous
read-first memory model (Yosys 0.33, without `chformal -lower`).

Cycle cost (Verilator, Stories260K shape, 8-token prompt, 4 lanes, stall 0), vs M4a:
time to first token 141,972 -> 143,500 (+1.1%); decode 28,443 -> 28,874 cycles/token
(+1.5%). The attention table read gained one state per key and SwiGLU two pipeline
stages. Timing and RAM mapping are unverified until the next Vivado run.

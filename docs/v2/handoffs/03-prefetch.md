# 03 · Sequence prefetch

The scaled compiler accepts `seq_prefetch=True` in the model spec. It issues
opcode 24 during the preceding layer's MLP for aligned, initialized FULL
prefixes. The engine caches up to eight beats of the first K head. WINDOW
layers and uninitialized prefixes use the ordinary path. Leave this opt-in
until larger workloads show a consistent gain.

Run `make test-host test-v2-prefetch synth-v2-axi PYTHON=.venv/bin/python`.
128 host tests passed. Yosys completed with latch warnings in scaled ops.
The [simulator counters](../evidence/seq-prefetch/measurements.txt) list
the single-lane configuration first and HBM32 second. Each cold and warm run
checked 34,288 words across 13 token boundaries with AXI stalls. Both kept
1,632 read beats and 192 write beats. Single-lane wait fell from 2,830 to
2,423 cycles with unchanged elapsed cycles. HBM32 wait fell from 11,875 to
11,448 and elapsed cycles from 256,665 to 256,205. Compare within each pair
because the memory configurations differ. These are synthetic simulations.

The earlier STATE fault test could fall through after Verilator's finish
and print a missing-fixture fatal even with a successful exit. Directed
tests now yield after finish. Rechecked STATE faults and five 1,728-word
runs with clean logs. Prefetch tests cover malformed requests, bus errors
and invalidation. Full regression and real checkpoint comparison follow
in the next handoff. No timing closure or board rate is established.

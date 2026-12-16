# V2 hardware telemetry

`v2_axi_top` keeps fifteen free-running 64-bit counters, reset to zero by
`reset`. Command `COUNTER_SNAPSHOT` (opcode 14) captures all fifteen
together at dispatch. It then writes them to scratch at `local` as
`(low, high)` 32-bit word pairs, 30 words in all. A following `DMA_STORE`
exports them. The compiler names live in `compiler/codegen.py`
(`COUNTER_NAMES`).

| Index | Name | Increments when |
| --- | --- | --- |
| 0 | `cycles` | every clock |
| 1 | `busy_cycles` | a foreground command or a prefetch is active |
| 2 | `completed_commands` | a completion handshake occurs |
| 3 | `narrow_read_beats` | a 32-bit `m_axi` R beat is accepted |
| 4 | `narrow_write_beats` | a 32-bit `m_axi` W beat is accepted |
| 5 | `stream_read_beats` | a wide `w_axi` R beat is accepted |
| 6 | `stream_starved_cycles` | the stream engine wants a weight beat and none is buffered |
| 7 | `matrix_cycles` | the FSM is in a GEMV/GEMM or STREAM_GEMV state |
| 8 | `vector_cycles` | the FSM is in a vector, attention or argmax/requantise state |
| 9 | `dma_wait_cycles` | the FSM waits on a foreground narrow DMA or gather |
| 10 | `host_wait_cycles` | the FSM is idle, not halted, and no command is offered |
| 11 | `config_commands` | a `CONFIG_UPDATE` is dispatched |
| 12 | `seq_read_beats` | adds every HBM lane's sequence-state read beats of the cycle |
| 13 | `seq_write_beats` | a sequence-state write beat is accepted |
| 14 | `seq_starved_cycles` | the attention unit waits for a key or value beat from the sequence state engine |

`stream_read_beats` (5) and `seq_read_beats` (12) add the beats of every HBM
lane in the cycle, so with several lanes they can grow by more than one per
cycle.

Encoding: `opcode=14`, tag in bits [15:8], scratch base in [63:48], and
every other bit zero. If the 30 words do not fit in scratch, the command
fails.

Use these counters, not the analytical cost model, as the performance
source of truth. `host_wait_cycles` measures how long the device waits
for the host to issue a command. It is zero in the testbench, which issues
commands back to back. On F2 it is the metric that shows whether
host-driven dispatch needs to move on-device.

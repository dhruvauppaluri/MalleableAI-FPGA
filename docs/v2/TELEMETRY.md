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
| 5 | `stream_read_beats` | adds the accepted wide weight beats across all HBM lanes |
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

## Lane snapshot

For opcode 14 leave bits 21:16 zero for the original page. Supply the exact
physical HBM_LANES count to select the lane page. Other nonzero values
fail. Allocate 2 × (HBM_LANES + 2) scratch words in low/high order.
Counters capture together at dispatch and continue running during export.

* Entries 0 through HBM_LANES − 1 count cycles with a read or write data
  handshake per lane. Simultaneous transfers count once.
* Entry HBM_LANES counts cycles in which a stalled stream or scaled engine
  has a corresponding fabric read address valid without ready on any lane.
  Concurrent waits count once. Response latency is outside this metric.
* The last entry holds the zero-extended last accepted CONFIG_UPDATE word,
  initially zero. This preserves tile and execution mode for inspection.
  It does not enable additional execution modes.

## Command ring simulation

The optional command_ring drives the existing 128-bit command port. Its
dedicated 34-bit AXI read master accepts one 32-byte slot at a time with
the command in the low half and zeros in the high half. The four-entry
FIFO fetches ahead of execution. Set a stable aligned base before reset
release. Use compiler.command_ring.publish with slots = 2^LG. Write the
returned segments before publishing the producer cursor. The consumer
cursor releases slots for reuse when fetched. Only SYNC completion pulses
authorize reading completed results. Reset both sides after a fault.

The existing host_wait_cycles counter includes idle cycles between
command completion and offering the next word. It does not count actual
host CPU time. One pulse covers a whole prefill batch or a decode step.

The command reader tracks two outstanding tags, allowing an independent
projection to run while a hint is in flight. The accelerator determines
when the next command is legal. A reused tag waits for retirement. SYNC
waits for both tags to drain and blocks the next issue through completion.
An unexpected tag, completion error or malformed fetch halts issue and
suppresses notification. The host must check the fault signal too.

## Decoder weight trace

Pass `+weight_trace` to the decoder testbench to report the counter 5
delta at each SYNC. WEIGHTS bytes equal accepted beats times STREAM_BYTES.
TOKEN read_bytes counts narrow reads independently. Sequence reads are
reported separately by counter 12. See [full Qwen measurements](handoffs/26-traffic.md).

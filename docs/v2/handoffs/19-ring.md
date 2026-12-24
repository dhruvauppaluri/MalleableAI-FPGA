# Installment 19 · Command ring overlap

The [command ring](../../../rtl/controller/command_ring.sv) now keeps two
outstanding tags and accepts either completion order. SYNC is a fence.
Duplicate tags wait. An unexpected completion halts the reader. See
[telemetry](../TELEMETRY.md#command-ring-simulation).

Run `make test-v2-ring-faults test-v2-ring PYTHON=.venv/bin/python`.
Both targets passed. On the same 561-command fixture, host_wait_cycles
fell from 567 to 11 with identical total cycles and 173,005 matching
reference words. This counter includes completion cycles during which
the next command can be offered but cannot yet be accepted.

A 64-entry ring wrapped repeatedly while submitting 3,096 commands.
24 prefetch requests overlapped projection for 715 cycles. Both schedules
matched 34,288 words across 13 SYNCs. Sequence starvation fell from 2,823
to 2,471 cycles with total cycles unchanged at 206,427. The HBM command
port is still a dedicated simulated interface. Board wiring remains open.

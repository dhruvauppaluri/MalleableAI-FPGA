# Installment 20 · Simulator host transport

[Transport](../../../compiler/transport.py) accepts a DecoderProgram with
128-bit commands, memory words, observation spans and optional counter
addresses. [Simulator](../../../sim/transport.py) implements one program per
context. Load the program, execute once, poll for completion and collect
unsigned words, 64-bit snapshots and per-SYNC cycles. Closing the context
terminates unfinished work and removes temporary files. Set ring=True for
a simulator built with RING_TEST. A future board implementation must obey
the same completion and buffer ownership rules.

The new +collect testbench mode takes ranges without expected values and
emits a distinct completion record. It never claims bit-exact verification.
The caller checks the actual outputs. Missing SYNCs, extra or truncated data,
unexpected ring mode and late fatal diagnostics fail closed.

Run `make test-host test-v2-transport test-v2-ring PYTHON=.venv/bin/python`.
146 host tests passed. One 3,844-command program produced 30,908 matching
words and 13 counter snapshots through both front ends. The independent
reference was computed after both simulator runs. The test compares
tokens, intermediates, caches and selected traffic counters. It exercises
four-query reuse, paged FULL and WINDOW, prefetch and greedy feedback.

The earlier grouped-query regression exited zero with 195 PASS records.
The separate archived regression at 43f7e40 is running. F2 implementation
and on-board equivalence remain open.

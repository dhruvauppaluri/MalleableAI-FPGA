# Installment 2 · STATE transport and snapshots

The top now accepts whole-slot SEQ_READ and SEQ_WRITE plus SEQ_COMMIT and
SEQ_ROLLBACK. The [command contract](../SCALED_INTEGER_CONTRACT.md#state-slot-transport)
defines the fields. Configure independent slots with compiler/state_slots.py.
A snapshot lowers to a read, a shadow write and a commit. The caller must
reserve a separate destination layer, address interval and scratch span.
The source stays readable. This also permits restoring a saved copy by
reversing the direction.

## Evidence

Run make test-v2-slots PYTHON=.venv/bin/python. The [recorded checks](../evidence/state-commands/slots.txt)
follow the Makefile order of 2, 4, 8, 1 and 32 HBM lanes. The final two use
LEGACY_OPS=0. Each verifies 1,728 words across 18 updates with stalls.
The fourth slot takes a snapshot every six updates. Readback checks cover
shadow isolation, discarded writes, an empty commit after rollback,
other-layer isolation and the snapshot after subsequent source mutations.
Eight directed faults cover malformed descriptors and commands, including
external address wrap. The host suite passed 126 tests. The full test-rtl
run was launched separately and is not counted in this targeted result.

## Boundaries and next work

One slot transfer must fit scratch. STATE word transport does not enable
a mixer or change ADR-0015. FULL and WINDOW paging remain standalone.
Next connect prefetch to the sequence reader and compare attention stalls
against an otherwise identical workload. Keep snapshot storage separate
from the live layers until sequence IDs have their own translation tables.

# Installment 15 · Sequence spill and restore

Use a 37-bit build and the [migration commands](../SCALED_INTEGER_CONTRACT.md#sequence-migration).
The host supplies the image location, geometry and committed length for
each layer. Spill before closing. Restore into an empty reservation after
reopening. Do not reuse a failed spill. Restore publishes only after the
final successful write. A failed restore can be retried from the beginning.

Run `make test-host test-v2-migration PYTHON=.venv/bin/python`.
138 host tests passed. Both one and 32 lanes matched 24,928 words at
137 checkpoints under stalls. The test spills one FULL and two WINDOW
histories, reuses and overwrites the source pages, restores to a different
mapping and continues attention. Checks include the packed DDR image,
physical HBM pools and attention results. Eleven negative cases per lane
configuration cover malformed requests, read and write failures and
publication. The earlier speculative regression completed with 175 passes.
The full combined regression is running separately.

This simulates an address-routed DDR window at 64 GiB on the striped AXI
fabric. The F2 shell must still route the high addresses to physical DDR.
There is no DDR bandwidth or clock measurement. The current mover issues
one beat at a time and requires aligned, whole-beat KV heads. STATE uses
the direct snapshot command within the same address map.

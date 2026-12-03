# Attention score buffer (M4a)

Pass 1 of attention stores each 72-bit normalised score in a 4096-entry buffer;
pass 2 reads it back instead of recomputing the dot product (`ATT_LOAD`).
Numerics are unchanged (two-pass, ADR-0012); single-pass online softmax is not
bit-exact. Limit: 4096 keys.

Verification: long-attention fixture (100..2049 keys) bit-exact at stall modes 0
and 3; full `make test-rtl`, lint and synth pass; sign-extension and index-width
mutants are caught.

Simulator cycles (Verilator/Icarus, no clock assumed), Stories260K shape:
time to first token 144,852 -> 141,972; decode 29,283 -> 28,443 cycles/token.
One attention case incl. loads: 256 keys 10,649 -> 10,137; 1,024 keys 29,945 -> 27,897.

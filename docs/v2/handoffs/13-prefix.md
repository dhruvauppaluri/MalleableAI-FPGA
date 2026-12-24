# Installment 13 · Shared KV prefixes

SEQ_COPY creates a read-only alias of committed positions. Reads split at
the fork even within a physical block. Private suffixes use the child's
existing pages. A parent cannot close until all children close. WINDOW
parents must also defer appends. Nested forks are rejected. This saves
the copy traffic while retaining full reservations for both owners.

Run `make test-host test-v2-paged-attention PYTHON=.venv/bin/python`.
137 host tests and 16 directed RTL checks passed. Both one and 32 lanes
matched 20,256 words over 100 checkpoints. The child forks at position
44, continues through 71, closes, then the parent resumes with independent
data. Two sliding windows and a full history share the command stream.
Ten rejection paths check pinning, bounds, drafts, aliasing and write counts.
The earlier paged regression finished with 171 passes and exit status zero.

See the [command fields](../SCALED_INTEGER_CONTRACT.md#shared-committed-histories).
Direct STATE snapshots and memory migration are next.

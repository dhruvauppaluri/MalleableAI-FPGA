# V2 next steps

In-repo V2 execution is complete on this branch: compile + INT8/INT4 greedy
decode on the fabric integer ops. Do not merge to `main`. Do not rerun
held-out/LFM. Do not restore OpenTPU.

Remaining **outside** this tree:

1. Physical FPGA when Quartus and a board exist (Phase 12).
2. INT4 quality on Qwen only with a **new** validation split, never consumed ones.
3. Optional: wire Icarus streaming_attention/kv_cache to the host engine cycle-accurately.

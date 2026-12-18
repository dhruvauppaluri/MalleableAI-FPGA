# 29 · Final local verification and handoff

Use the [plan audit](../LOCAL_PLAN_AUDIT.md) for every workstream. The
[corrected projection baseline](../evidence/qwen3-correction/README.md)
passed 1,203/1,245 on its frozen validation split. Separately, all eight
[precision records](../evidence/kv-validation/README.md) passed. Independent
C2 confirmation matched 1,095/1,141 with mean NLL up 0.2644%. The fallback
layers were 3 and 14. These synthetic passages are consumed. Keep production
Q16 and preserve the existing release policy.

| Check | Result |
|---|---|
| make test-host PYTHON=.venv/bin/python | 149 passed, including offline record checks |
| make -j3 test-rtl PYTHON=.venv/bin/python | Exit 0 with 198 PASS lines including both page swap runs |
| make synth-v2-axi | Six Yosys configurations passed the latch assertion |
| [Reader safety](27-reader-safety.md) | 14 frames in both modes, four outstanding bursts per lane |
| [Qwen3 traffic](26-traffic.md) | Both 28-layer runs matched 5,288,030 words each |

Next run current-size Vivado OOC and inspect area, setup slack and memory
mapping before choosing pipeline cuts. The shell needs DDR, HBM and command
wiring before board measurement. Paid F2 steps each require approval.
Additional real-model gates need their checkpoints, independent data and
the applicable arithmetic decisions. PR review and merge remain with the
owner. No physical tokens/s or release approval is claimed.

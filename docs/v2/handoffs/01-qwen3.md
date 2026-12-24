# Installment 1 · Corrected Qwen3 and local component verification

The branch starts from 6eaef8a. The [local results](../evidence/local-expansion/README.md)
give reproduction commands, measured cycles and limitations. The
[quality gate](../evidence/qwen3-correction/README.md) passed at 96.63%
agreement on 1,245 validation targets. Preserve all consumed splits.

The 28-layer compact tied run passed 5,288,030 comparisons. Host tests
passed 124 cases. The main RTL run emitted 136 PASS records and the
additional local targets emitted 22. The component tests now also run
under test-rtl, so future totals overlap. No board results are available.

## Next work

Connect the engine's STATE read, write, commit and rollback ports to
top-level commands. Exercise bad descriptors, shadow isolation, rollback
and readback under stalls. Keep the mixer experiments disabled until
checkpoint gates and numeric decisions are available. The paging model
still uses standalone block ports. See [next steps](../NEXT_STEPS.md).

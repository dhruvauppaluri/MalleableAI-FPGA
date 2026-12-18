# Installment 17 · Host migration layout

Use [SequenceImage](../../../compiler/sequence_migration.py) with an ordered
tuple of KVLayer descriptors. Supply the configured ring size for a sliding
layer, including batch slack. The image packs retained entries in layer
order and validates alignment, descriptor bounds and the end of the DDR
allocation. Use the same image for restore. The host owns the allocation
and must await all spill completions before releasing the source.

For 28 layers of eight 128-component KV heads at 4,096 positions the
computed image occupies 896 MiB. This is layout arithmetic. The simulation
uses two heads with eight components and three layers.

Run `make test-host test-v2-migration PYTHON=.venv/bin/python`.
All 142 host tests passed. The one- and 32-lane fixtures consumed the
planner's commands while independently computing expected DDR offsets,
HBM contents and attention outputs. Both matched 24,928 reference words
at 137 checkpoints and passed the fault suite.

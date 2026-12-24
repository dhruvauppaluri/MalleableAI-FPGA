# 23 · Audit the precision study without inference

Run `.venv/bin/python -m unittest tests.test_kv_evidence`. The pilot
records pass the consistency checks. Mutated records fail on missing
runs, incorrect factors, gate values, calibration, fallback or provenance.
The pilot remains too small for validation. All 147 host tests passed.

For the expanded study, [the run metadata](../evidence/kv-validation/provenance.json)
records the versions and hashes observed in the baseline. All eight source
hashes and the manifest matched the Git objects at f08551a. The checkpoint,
config, tokenizer and native helper matched local file digests. The expanded
study is still running. Only validate its complete eight rows once available.
Never repeat inference on these passages.

# 28 · Calibration selection and full regression

The [selection](../evidence/kv-validation/selection.json) binds the first
seven JSONL rows, including newlines, to the C2 configuration. All four
individual factors passed. C1 matched 1,047/1,105. Calibration matched
1,089/1,118 before fallback. Only layers 3 and 14 (zero-based) exceeded
the predeclared 1% relative context L2 threshold. The scoring process
already locked that choice before confirmation. The independent C2
result is pending. Do not rescore the passages.

The latest isolated `make -j3 test-rtl` exited zero with 198 PASS lines.
The run included the weight-trace testbench at ee5b746 and both
22,464-word page-reuse checks. No RTL or simulation source changed in
installment 27.

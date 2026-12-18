# Installment 16 · Grouped query reuse

One SEQ_ATTEND now covers up to eight adjacent query heads per KV head.
Pairs share the two existing scratch ports and hold a K or V beat until
the final pair consumes it. Two registered score banks hold four queries
each. Larger groups split into chunks. At 4,096 scores this allocates
288 KiB for scores. Physical area and timing require Vivado.

Run `make test-v2-grouped-queries PYTHON=.venv/bin/python`. Each case
uses two KV heads, 33 prompt positions, two decode steps, noncontiguous
pages, random stalls and full intermediate checks. The runner requires
exact read and write counts and successful reference checks for both
schedules. See [all nine comparisons](../evidence/grouped-queries/counters.txt).
For eight queries, reads fell from 20,160 to 2,520 and simulator cycles
from 228,405 to 183,569. Nine queries require two passes. For two queries
the existing paired encoding remains unchanged.

139 host tests, 29 directed checks and six generic Yosys configurations
passed. A regression launched before the encoding change mixed a new
four-query fixture with an old simulator and failed at command tag 78.
A clean rebuild matched all 2,672 words of that fixture. The combined
regression is running in a new directory.

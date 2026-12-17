# 04 · Page storage over AXI

Run `make test-v2-pages PYTHON=.venv/bin/python`. It replays the same Python
trace against the original page RAM and two independent AXI memories. Each
run passed 28,659 transactions including interleaved sequences, rollback,
copy, spill, restore and fault retry. Each saw 2,441 prefetch reads and all
64 physical IDs returned. Address preceded data for 1,557 HBM and 1,239
DDR cycles. Data preceded address for 1,643 and 1,336 cycles respectively.
The directed suite checked alignment, overflow, the final 32-byte beat,
read errors, late RLAST drain and recovery. Verilator lint and generic
Yosys synthesis with `check -assert` passed for page_axi. The separate
test-v2-local run emitted 22 passes on the preceding commit.

Each page is eight 32-bit slices. The manager holds its request through
completion. The adapter issues one aligned 256-bit beat at a time with
lower ARQOS for prefetch. External logic must supply fixed ID zero and
other unused sidebands. The RAM fixture uses 2 KiB aligned pools and models
failed writes as preserving old contents. The bridge cannot guarantee that
property of a physical memory system.

The two bridges are connected in the testbench only. Next route logical
sequence addresses through the page table in the decoder, arbitrate with
weight traffic and test wider state across slices. No board DDR or HBM
throughput has been measured. Full decoder results follow separately.

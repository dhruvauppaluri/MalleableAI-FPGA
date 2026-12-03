# Evidence: banked scratch and the product build (M3, 2026-12-03)

Simulator and Yosys results only; nothing here is a Vivado result.

| File | What it shows |
| --- | --- |
| `memories-12288.txt` | Memories Yosys infers in the product `v2_axi_top` at the decoder's scratch size. Scratch is 72 memories of 1536x32 (9 read ports x 8 banks), each with one read and one write port. The old design was one register array of 393,216 bits with about 19 read ports and 9 writers, which Vivado mapped to flip-flops. |
| `scratch-mem-xcup.txt` | Yosys `synth_xilinx -family xcup` on `scratch_mem` alone at 12,288 words and 9 read ports: about 69k LUTs of distributed RAM (8,640 RAM64M8) plus 19k of read logic, roughly 7% of the VU47P. A trend, not a Vivado number. |
| `results.json` | Decoder benchmark: identical cycles to M2 (decode 29,283/token, time to first token 144,852). The banked memory and write arbitration cost nothing on this workload. |
| `make-test-rtl.log` | Full `make test-rtl` (60 PASS lines). |
| `make-lint-synth.log`, `synthesis-summary.txt` | Lint and structural synthesis, including the product build and one `LEGACY_OPS=1` configuration. The product cell count no longer depends on the column or lane parameters, because the column engine is not built. |
| `formal-dma.txt` | The bounded DMA proof still holds with the new `local_write_ready` backpressure input (run without `chformal -lower`, which this container's Yosys 0.33 lacks; the Makefile's `formal-v2-dma` needs Yosys 0.34 or newer). |

## What changed

- `rtl/memory/scratch_mem.sv`: banked memory (bank = address mod 8). Each (read port, bank) memory has one
  write port and one asynchronous read port, which maps to distributed RAM. Up to 8 consecutive words are
  written per cycle. A simulation-only shadow array backs `peek` and checks every read.
- `v2_axi_top`: the readers that are never active together (argmax, gather index, DMA store, stream loads,
  legacy vector ops) share read port A0 through an address mux; the scaled unit's vector lanes and third
  operand have their own ports. Writers go through one write bus: compute writers win, a DMA beat waits
  (`RREADY` low) only when it collides on a bank. The FSM's own writes are staged for one cycle.
- `LEGACY_OPS` (default 0 = product): the column GEMV/GEMM, legacy vector/attention ops and their opcodes
  are generated out. A multi-port mirror array exists only when `LEGACY_OPS=1`, for the column GEMV.
- `make test-v2-product` runs the product build (Verilator, `LEGACY_OPS=0`) through the stream, boundary and
  fault checks and the streamed decoder, and confirms it rejects a legacy-opcode program.

## Found on the way

- The counter-snapshot test hard-coded an 8,192-word memory and failed on the 65,536-word Verilator build; it
  now derives its out-of-range address from the memory size.
- A recipe that piped a simulator into `grep | tail` could pass without a PASS line. The product checks now
  fail when the line is missing.

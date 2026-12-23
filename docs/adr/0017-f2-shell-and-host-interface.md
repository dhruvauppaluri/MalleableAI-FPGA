# ADR 0017 — F2 shell, memory map and host interface

Accepted for implementation (owner direction, 2026-12-22). Verified in simulation; not built into an image and never run on a card. It replaces the OpenTPU-era platform design (PRs 5 to 7, retired by ADR-0011).

## Context

The core meets 250 MHz on its own after routing (stage 1n, +0.006 ns, out of context). To run on AWS F2 it needs HBM, a way for the host to load weights and commands, and timing counters. The shell gives the customer logic a 250 MHz clock, an AXI4-Lite register port (OCL), a 512-bit AXI4 memory port (PCIS) and HBM behind AWS's `cl_hbm` IP. A PCIS transaction that takes longer than 8 µs times out and the image must be reloaded.

## Decision

1. **One clock.** The core, bridges and all HBM ports use the shell's 250 MHz `clk_main_a0`; 250 MHz is a clock rate AWS supports for the HBM ports. There are no clock crossings in the data path. The eight lanes can carry at most 8 × 32 B × 250 MHz = 64 GB/s. A 450 MHz port clock would raise the ceiling of each lane and stays a later option.
2. **Small Shell, no DMA engine.** The host writes memory through a write-combining mapping of BAR4. This needs no kernel driver.
3. **Eleven HBM ports.** Eight lanes, the host, the core's 32-bit data port and the command ring. HBM's switch lets each port reach all 16 GB, so nothing is arbitrated in fabric.
4. **One logical address.** Every master uses the same 34-bit address. Logical `A` maps to physical `{A[14:12], A[33:15], A[11:0]}` (`rtl/f2/f2_address_map.svh`). Lane *i* then owns physical gigabytes 2*i* to 2*i*+2, and its HBM port 4*i* sits on the first of its four pseudo-channels. No burst crosses 4 KB, so mapping the start address maps the burst.
5. **Commands through a ring in HBM**, 1,024 slots of 32 bytes. The host writes slots, then moves the producer register. It reads back the end of every 4 KB page before moving the cursor, because pages lie in different channels and one page's arrival says nothing about another's.
6. **Drained reset.** The host holds the core in reset while loading. A reset request first stops new addresses, lets accepted writes finish and drops late read data. The core resets when no transaction of its own is open. Without this, a reply to an aborted run reaches the next one; a test shows it. A force bit covers memory that never answers.
7. **Timing on the card.** The register block stamps each SYNC with a 48-bit cycle count since reset, and stamps the last producer write. Time to first token and the time between tokens come from these stamps, not from host clocks.

The registers are listed at the top of `rtl/f2/f2_regs.sv`. The interface version is 1; any incompatible change must raise it.

## Verification

- `axi_lane_adapter` at ratios 1, 2 and 4: random tests and bounded proofs.
- `make test-f2-bridges`: host and word bridges against an HBM model that delays write visibility, stalls at random and checks each AXI3 rule.
- `make test-f2-core`: a whole decoder loaded over PCIS, run through the ring and read back, compared with the bit-exact reference; with 40 aborted runs, with stalls, and with an injected HBM error. `test-f2-core-qwen` does the same at the product size.
- `make test-f2-driver`: the real host driver (`compiler/f2_card.py`) operating the simulated design.

Not covered by simulation: AWS's shell, the real HBM's latency and switch, PCIe ordering, and write combining. Those need the card.

## Consequences

The core's 32-bit data port reaches only the first 4 GB of logical addresses. Lane bandwidth on the card depends on HBM latency, which the simulation model only assumes; no throughput is claimed until it is measured.

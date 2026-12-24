# ADR-0018: A weight engine as wide as HBM

Status: accepted by the owner's instruction of 2026-12-23 ("widen the matrix engine, make it
as wide as can be"). It replaces `stream_gemv` and `hbm_striped_reader` in the F2 build only.
The numeric contract (ADR-0012 and its residual projection) does not change.

Outcome, 2026-12-23: it meets 250 MHz after routing and decodes Qwen3-0.6B at 151.3 tokens/s
on the card at 32 prompt and 32 generated tokens, bit for bit
([results](../v2/evidence/f2-wide-20261223/card/README.md)).

## Why

On the card, matrix work took 85% of a decode step and never waited for weights
([measurements](../v2/evidence/f2-card-20261223/README.md)). It reads 128 bytes a cycle. HBM has
32 ports of 32 bytes, so 1,024 bytes a cycle is the most that ports on the 250 MHz clock can
deliver. The HBM itself is rated above that, so running the ports faster than the core is a
later step, not part of this one.

## Decision

1. **1,024 weight bytes a cycle, 32 from each HBM port.** Port i holds bytes 32i to 32i+31 of
   every wide beat, in its own pseudo-channel. Weight traffic never crosses the HBM switch.
2. **Compute next to the port.** Each port has its own FIFO, activation bytes, 32 multipliers
   for each of two inputs and an adder tree. Only two sums and one row scale leave a slice.
   Collecting 8,192 weight bits in one place would cost far more wiring and block RAM.
3. **Two inputs a pass**, the high and low parts of one activation vector. Both share the
   weight, so one DSP makes both products: `w * (a1 * 2^18 + a0)`, four of them summed in
   the DSP cascade. The low field holds four products (at most 65,536 in size) in 18 signed bits.
4. **No stalls after the FIFOs.** The engine starts a beat only when all 32 ports have it.
   A row a cycle then flows through a fixed pipeline, one restoration unit for each input,
   and leaves as four-word writes. Nothing downstream can block, so there is no result queue.
5. **Addresses.** Logical 4 KB chunks now rotate over all 32 pseudo-channels instead of 8, and
   each lane still reaches only its own four. The compiler permutes weights inside 128 KB
   blocks so that every port reads one contiguous run.
6. **Shared ports.** The eight sequence-state lanes, host, data port and command ring keep
   their HBM ports and share them with the weights. The AXI ID says whose data returns.

## Consequences

- Scale groups are 256 rows. The matrix command is unchanged; its address counts wide beats.
- Prefill batches are two tokens instead of four.
- Embedding rows are stored a second time in ordinary order (155 MB for Qwen3-0.6B).
- If a result overflows, up to three valid rows just before it may be left unwritten. The
  command still fails and halts the core.
- The register block's version is 2 and its shape field holds the logarithm of the beat size.
- Programs compiled for the old image do not run on the new one. The driver refuses them.

## Around the engine

With the matrix work shorter, these cost a large part of a step, so the build changes them too:

- `PREFETCH` (opcode 6) copies normalization gains into the scratch while a matrix command
  runs. The data port has a 64-beat read buffer, so its traffic never holds up the weights
  on the port they share.
- The KV append reads eight words a cycle and writes a 512-byte burst for each head entry.
  Caches start on 4 KB boundaries.
- `HEAD_GATHER` is illegal in this build. One ordinary gather reads a packed embedding row
  and its correction from the second copy.
- Sixteen vector lanes replace eight. Lanes that read consecutive words share one copy of the
  scratch, so this needs about 160 UltraRAMs; a copy for each lane would need 768. SwiGLU keeps
  eight lanes because its table lookups are not consecutive.
- RMS normalization divides by a power-of-two length with a shift. The result is the same.

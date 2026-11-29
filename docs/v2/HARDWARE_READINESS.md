# Hardware readiness

The repository's Quartus projects target Cyclone V `5CSEMA5F31C6` with
virtual pins for individual dense kernels. There is no board wrapper or
timing-closed integrated V2 design. The full batch-one decoder elaborates and passes
Icarus Verilog 12.0 simulation. Quartus and the target board are unavailable.

The v1 scratchpad has multiple combinational reads and variable byte
selection. Resource scaling and efficient block RAM inference are open.
Budget memory ports and bank weights across active matrix columns before
increasing compute width. After preliminary synthesis, require a board
wrapper, actual memory controller and host interface, clocks and
constraints, post-fit resource use, timing reports, and board validation
before reporting physical token rates.

Run `make synth-v2-axi` with Yosys 0.52 to check the integrated hierarchy
and collect generic RTLIL cell counts at the default scratch capacity of
256 words.

| Matrix columns | Lanes | Generic cells | Generic multipliers | Collected memories |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 1204 | 50 | 5 |
| 1 | 16 | 1384 | 62 | 5 |
| 2 | 16 | 1543 | 78 | 5 |
| 4 | 16 | 1856 | 111 | 5 |
| 8 | 16 | 2483 | 178 | 5 |

These counts precede technology mapping and carry no DSP, LUT, BRAM, or
Fmax claim. The 8 × 16 design needs an explicit port/banking plan before
drawing conclusions about target resource use.

At 2,048 words, the 8-column, 16-lane scratch elaborates to one generic
memory with 50 read ports and 12 write ports. Packed-word sharing reduces
the operand reader count to at most five reads per column tile, including
unaligned lane settings. This is still a physical mapping blocker.
Use a registered, mapped banking design and verify port arbitration
before estimating BRAM or attempting timing closure. Without Quartus,
the target board, and a device-side host transport, the repository has no
measured physical clock or tokens/s.

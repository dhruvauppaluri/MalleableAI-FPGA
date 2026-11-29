# Hardware readiness

The repository's Quartus projects target Cyclone V `5CSEMA5F31C6` with
virtual pins for individual dense kernels. There is no board wrapper or
timing-closed integrated V2 design. The v1 AXI slice elaborates and passes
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
| 1 | 4 | 655 | 7 | 1 |
| 1 | 16 | 847 | 19 | 1 |
| 2 | 16 | 1007 | 35 | 1 |
| 4 | 16 | 1322 | 68 | 1 |
| 8 | 16 | 1953 | 135 | 1 |

These counts precede technology mapping and carry no DSP, LUT, BRAM, or
Fmax claim. The 8 × 16 design needs an explicit port/banking plan before
drawing conclusions about target resource use.

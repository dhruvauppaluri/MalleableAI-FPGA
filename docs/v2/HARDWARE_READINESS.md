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

Yosys 0.52 passed preliminary RTL preprocessing and structural checks for
the default four-lane, 256-word design. The hierarchy reported 445 generic
RTLIL cells, including one collected memory and five multipliers. These
counts precede technology mapping and carry no DSP, LUT, BRAM, or Fmax
claim. Reproduce by reading the Makefile's V2_AXI_RTL sources and running
`hierarchy -check -top v2_axi_top; proc; opt; memory_collect; opt;
check -assert; stat`.

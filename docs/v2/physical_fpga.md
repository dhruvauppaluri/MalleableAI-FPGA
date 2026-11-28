# Phase 12 — physical FPGA

**Status: unavailable on this machine and not claimed.**

- Quartus Prime is not installed (`quartus_sh` missing).
- Existing Quartus projects cover `int8_mac` and `int8_dot_product` only
  (Cyclone V 5CSEMA5F31C6, virtual pins). They do not compile
  `malleable_accelerator_top` or the V2 KV/attention/SwiGLU modules.
- OpenTPU Kintex-7 board figures in `third_party/opentpu/docs/board.md` are
  upstream documentation, not a Malleable dense-top measurement.
- AWS, HBM, AFI, and board programming remain excluded.

No Fmax, power, or board tokens/s is reported for V2.

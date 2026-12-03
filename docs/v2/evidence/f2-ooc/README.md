# V2 AXI top on AWS F2 — Vivado out-of-context synthesis

## Host and inputs

- Host DMI reports Amazon EC2 `f2.6xlarge`. The OS is Ubuntu 24.04.1 LTS on x86-64.
- Vivado 2025.2 (SW build 6299465) obtained a synthesis license for the VU47P.
- PCIe enumerated the FPGA application and management functions at
  `34:00.0` (`1d0f:9048`) and `34:00.1` (`1d0f:9248`). Neither
  function had a bound kernel driver. The loaded image state was unverified.
- RTL source commit was `134813d9b9da7563603672220b6dddc7a2297fc1`.
  [synth.tcl](synth.tcl) reads the Makefile's `V2_AXI_RTL` list and
  synthesizes `v2_axi_top` with the default parameters, including 256
  scratch words, 4 vector lanes, and a 256-bit weight port.
- Target part was `xcvu47p-fsvh2892-2-e`, as selected by the
  [AWS HDK 2025.2 project](https://github.com/aws/aws-fpga-resources/blob/Vivado_2025.2-hdk/common/ip/cl_ip/cl_ip.xpr).
  The clock constraint was 4.000 ns (250 MHz), with timing scoped to
  internal paths. The AXI ports have no I/O delay constraints.

## Reproduce

From the repository root, with Vivado 2025.2 on `PATH`:

```sh
mkdir -p build/f2-ooc/aws-part
cd build/f2-ooc/aws-part
vivado -mode batch -source ../../../docs/v2/evidence/f2-ooc/synth.tcl
```

The run writes its reports and synthesized checkpoint to the working directory.

## Post-synthesis utilization

The completed run used `-no_timing_driven`. To reproduce these results,
append `-tclargs -no_timing_driven` to the command above. The 4 ns
clock still applies to post-synthesis timing analysis.

| Resource | Used | Full VU47P | Utilization |
| --- | ---: | ---: | ---: |
| CLB LUTs | 239,636 | 1,303,680 | 18.38% |
| CLB registers | 13,988 | 2,607,360 | 0.54% |
| DSPs | 170 | 9,024 | 1.88% |
| BRAM tiles | 512 | 2,016 | 25.40% |
| URAM | 0 | 960 | 0.00% |

There were zero inferred latches. The 512 BRAM tiles represent 1,024
RAMB18s in `weight_stream`. Vivado mapped `scratch_reg` to registers
and cited multiple write ports and unsupported access patterns
(`Synth 8-4767`). `v2_scaled_ops` accounted for 101,107 LUTs.
See [utilization](utilization.rpt) and
[hierarchical utilization](utilization_hierarchical.rpt) for details.

## Post-synthesis timing at 250 MHz

| Metric | Result |
| --- | ---: |
| Worst negative setup slack | −70.900 ns |
| Total negative setup slack | −606,403.375 ns |
| Failing setup endpoints | 10,464 of 44,248 |
| Worst hold slack | +0.042 ns |
| Failing hold endpoints | 0 |

The worst setup path ran from `scaled_transform/lane_reg[1]` to
`scratch_reg[224][15]`. Vivado estimated 74.883 ns of datapath delay
across 717 logic levels, including 601 CARRY8 stages. The clock source
location (`HD.CLK_SRC`) was unspecified, so the report lacks a
shell-based clock delay and skew estimate. The reported route delay
is a synthesis estimate. Shell integration, place and route, and
FPGA execution remain pending. See [timing summary](timing_summary.rpt).

The default timing-driven attempt was stopped after approximately 24 minutes
while still in timing optimization. The completed synthesis took 6 min 23 s
inside `synth_design` and produced a local checkpoint under
`build/f2-ooc/no-timing-driven/`. Report copies omit the internal host name.

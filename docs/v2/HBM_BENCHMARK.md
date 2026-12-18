# HBM benchmark

`rtl/memory/hbm_bench.sv` measures the HBM lanes on their own, independent of the accelerator. This is plan step P0 (simulation) and the first half of P8 (F2). Nothing in this file has run on F2 yet. Every F2 step below is a paid AWS action that needs the owner's approval first.

## What it measures

There is one traffic generator per lane, each working in its own region using lane-local addresses.

| Setting | Values |
|---|---|
| `mode` | 0 read, 1 write, 2 write a burst then read it back |
| `pattern` | 0 sequential, 1 random 4 KB page (sequential inside a page) |
| `verify` | Reads compare against the pattern written from (lane, address) |
| `burst_beats` | 1–16 for AXI3 pseudo-channel ports, up to the 4 KB limit for AXI4 |
| `outstanding` | Reads in flight per lane, 1–32 |
| `bursts`, `region_log2`, `lane_mask` | Burst count, region size, active lanes |

The results for each lane, read through the result port, are: beats read, beats written, cycles from start to the lane's last response, read latency from AR accepted to first beat (minimum, sum and maximum), mismatches, and bus errors.

## Simulation (done)

`make test-v2-hbm` runs `sim/hbm_bench_tb.sv`. That testbench checks:

- a write pass and then a verified read pass with zero mismatches and exact beat counts
- mixed write/read-back traffic on random pages
- detection of one corrupted word
- counting of bus errors
- latency accounting
- the result port

It also prints a sweep over outstanding depth against the lane model (latency 20 cycles, one beat per cycle):

| Outstanding 16-beat bursts | Beats per cycle per lane | Mean latency (cycles) |
|---:|---:|---:|
| 1 | 0.42 | 22 |
| 2 | 0.84 | 22 |
| 4 | 0.99 | 47 |
| 8–32 | 0.99 | 109–435 (queueing) |

These figures describe the lane model only, not HBM. The method carries over to F2: by Little's law a lane needs about latency ÷ burst length + 1 bursts in flight. An F2 pseudo-channel's read latency is not measured yet. If it is 50–70 port clocks, as is typical for HBM, AXI3 16-beat bursts need about 5–6 outstanding per lane. The accelerator's `STREAM_OUTSTANDING` (4 today) should be set from the measured value.

## F2 run plan (needs approval for each paid step)

1. **Build:** wrap `hbm_bench` in the AWS F2 custom-logic shell. The control and result registers go on the shell's AXI-Lite (OCL) interface. The 32 lanes go to the 32 HBM pseudo-channel ports, natively at 256-bit AXI3; a second build adds `axi_lane_adapter` plus the AWS clock converter for the 512-bit AXI4 configuration. This is an AFI build, which takes hours of paid instance time.
2. **Run matrix**, for each of `LANE_256_AXI3` and `LANE_512_AXI4`:
   - read, write, and write/read-back
   - sequential and random pages
   - burst 4, 8 and 16
   - outstanding 1–32
   - 1, 8, 16 and 32 active lanes
3. **Record** the shell version, AFI and bitstream hashes, port clock and fabric clock, then for each cell: beats, cycles, bandwidth, latency (minimum, mean, maximum), mismatches and errors. Keep this separate from simulation evidence.
4. **Decide** from the measurements: set `STREAM_OUTSTANDING`, `LANE_MAX_BURST` and `LANE_STRIPE`; choose 256- or 512-bit lanes; replace the plan's 370 GB/s stretch target with the measured figure.

## Related

- Lanes, fabric and adapter: `rtl/memory/hbm_striped_reader.sv`, `rtl/memory/hbm_lane_fabric.sv`, `rtl/memory/axi_lane_adapter.sv`
- Accelerator-side lane study (simulated cycles): `docs/v2/evidence/seq-engine-20261215/`
- Plan: `docs/v2/SEQUENCE_STATE_ENGINE_PLAN.md`, ADR-0014

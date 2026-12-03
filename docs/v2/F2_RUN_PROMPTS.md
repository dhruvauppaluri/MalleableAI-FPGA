# Running synthesis on the AWS F2 instance

These steps cost nothing beyond the hours the instance is running. They do not
create AFIs, start other instances or touch any AWS API. Stop the instance in
the EC2 console when you are done (stopping keeps the disk; terminating deletes it).

## 1. Re-synthesise the current design (about 30-60 minutes)

On the instance, start Codex in the repository (`cd MalleableAI-FPGA && git pull && codex`) and give it:

> Read AGENTS.md and docs/v2/F2_RUN_PROMPTS.md. We are on the AWS F2 instance.
> Do not change any RTL, compiler or test file and do not create or modify any AWS resource.
> 1. `git pull` so the checkout matches main. Make sure Vivado 2025.2 is on PATH (source its settings64.sh).
> 2. Run `tools/f2/run_synth.sh baseline`. If it is still in timing optimization after 45 minutes, stop it and run
>    `tools/f2/run_synth.sh baseline -no_timing_driven` instead, and say that you did.
> 3. Run `tools/f2/run_synth.sh hier -flatten none` (same rule about `-no_timing_driven`).
> 4. Report, for each run, the lines of summary.txt, and for `hier` the per-module table from utilization_hierarchical.rpt.
> 5. Tell me the paths of the two `.patch` files under build/f2/. Do not push anything.

Then download the two `.patch` files and send them to Claude. If Vivado is not on PATH:
`find / -name settings64.sh -path '*Vivado*' 2>/dev/null | head`, then `source` the 2025.2 one.

`tools/f2/run_synth.sh` runs `tools/f2/synth.tcl` (out-of-context synthesis for `xcvu47p-fsvh2892-2-e`
at 4 ns, `LOCAL_WORDS=12288`, 8-element heads), writes redacted reports under `docs/v2/evidence/f2-LABEL-DATE/`,
commits them on a new branch and writes the patch. Host names, license servers and IP addresses are redacted.

## 2. What the numbers should show

The 2026-12-03 baseline (`evidence/f2-ooc/`, before the M1-M3 changes) is the comparison. Expected changes if the
work did what it was meant to do, and what a miss would mean:

| Check | Before | Expected now | If not |
| --- | --- | --- | --- |
| Worst setup slack at 250 MHz | -70.9 ns (717 logic levels, 601 carry stages) | far better; the dividers are gone | read `timing_top10.rpt` for the new longest path |
| `v2_scaled_ops` LUTs | 101,107 | tens of times fewer | the dividers are still being built combinationally |
| `stream_gemv` block RAM | 1,024 RAMB18 | about 32 RAMB18 | read `synth.log` for `Synth 8-` RAM messages about `activation_bank` |
| `stream_gemv` DSPs | 16 | about 144 | the 8x8 products were not placed in DSPs |
| Scratch | `scratch_reg` in registers (`Synth 8-4767`) | distributed RAM (LUTRAM), about 70-90k LUTs | `summary.txt` counts the 8-4767 messages |
| Whole design | 239,636 LUTs, 13,988 registers | LUTs dominated by the LUTRAM scratch | `ram_utilization.rpt` shows each memory's style |

## 3. Optional variants (run only if asked)

```sh
tools/f2/run_synth.sh lanes8 -generic LOCAL_WORDS=12288 -generic HEAD_DIM=8 -generic VECTOR_LANES=8
tools/f2/run_synth.sh clk300 -clock_ns 3.33
```

## 4. Checking the tooling without Vivado

```sh
make test-f2-tools    # needs tclsh; stubs the Vivado commands and uses a fake vivado
```

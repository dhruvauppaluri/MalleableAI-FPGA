# AWS F2 deployment requirements

**2026-12-22:** the wrapper, memory map, host interface and device transport below now exist
and pass in simulation ([handoff 39](handoffs/39-f2-shell.md)). Timing in the shell, the image
and every on-device measurement are open. The rest of this page is the earlier checklist.

Updated 2026-11-30. This checklist records gaps visible in the current V2 source and
its acceptance notes. It is a preparation plan, not a claim that the design is
ready to deploy or that an AWS F2 instance has been used.

## Current evidence and release gates

- The scale preserving contract passes a fresh 2,799 position Stories260K
  corpus. Agreement is 97.25% and NLL degradation is 0.118%. The independent
  llama2.c floating reference agrees on all 2,799 positions. Full metrics and
  hashes are in `evidence/scaled-acceptance/results.json`. This closes the
  numerical gate for the tested pinned shape. It does not certify other models.
- RTL subtypes 11 to 16 implement the scale preserving vector path and a compiler
  generated five layer checkpoint tape. An 11 position run with 8/4/2/8 columns,
  changing lanes at synchronization boundaries, passed 122,760 intermediate,
  logit, token and KV checks under variable AXI backpressure. This is simulated
  integrated evidence.
- Existing integrated simulation evidence is not F2 evidence. The repository has
  no measured F2 clock, memory bandwidth, time to first token, or token throughput.
  Simulated cycles and generic synthesis counts must not be reported as board rates.

## Platform work required

1. **Numerical acceptance:** repair and freeze the scaled arithmetic; compare
   intermediate activations, KV state, logits, and greedy tokens against an
   independent reference on fresh, authorized checkpoint data. Preserve frozen
   split boundaries and report reference quality separately from RTL agreement.
2. **F2-compatible hardware build:** define the actual target configuration and
   board wrapper, clocks, resets, constraints, host interface, and memory
   controller. The current hardware readiness notes describe Cyclone V projects,
   not an F2 build or signoff.
3. **Physical memory architecture:** map the scratchpad and operands to available
   F2 memory resources, define banking/port arbitration for the active matrix
   width, and verify mapped reads/writes under stalls. Current source documents
   unresolved multiport memory mapping; generic Yosys memory/cell counts are only
   preliminary structural data.
4. **Complete decoder path:** lower supported pretrained dimensions, including
   wider heads, tiled vocabulary, and larger KV allocation. Current prompt
   scheduling processes one causal position at a time; GEMM scheduling where
   dependencies permit remains a stated next step.
5. **Timing and resource closure:** use the target vendor flow to produce mapped
   resource utilization, timing constraints/reports, and a timing-closed integrated
   design. Quartus/Yosys generic results do not establish F2 timing, power, or
   capacity.
6. **Host and deployment transport:** implement and exercise device-side
   instruction feeding, parameter/prompt transfer, completion/error handling, and
   output collection on the actual platform. No F2 shell/HDK/AFI workflow or
   device transport is evidenced in the current V2 readiness documents.
7. **On-device measurement:** after numerical, functional, and timing gates pass,
   record the actual checkpoint/configuration hashes, clock, memory service,
   time to first token, prefill/decode latency, and throughput on F2. Keep these
   distinct from simulation and host-reference results.

## Software preparation that can proceed before hardware access

- Keep the decoder compiler and artifact manifest target-agnostic. Define explicit
  capability checks for supported tensor shapes, head dimensions, cache capacity,
  memory layout, and numeric subtypes; reject unsupported models before export.
- Emit reproducible parameter images, instruction streams, prompt inputs, and
  expected intermediate/output fixtures with hashes and a schema version. Preserve
  explicit error and completion status so host orchestration can stop on failed
  commands and discard partial outputs.
- Add a deployment adapter boundary for load, execute, poll, and collect operations,
  with a simulator implementation for contract development. Do not label simulator
  timing as F2 performance.
- Prepare benchmark scripts and result schemas for checkpoint identity, cold-load
  time, time-to-first-token, prefill/decode token counts and latency, and effective
  throughput. Populate them only with measured device data once the platform exists.

## Exit criteria

F2 deployment acceptance requires all of the following: a passing frozen numerical
quality gate; complete lowered RTL for the supported model; bit-exact or explicitly
bounded intermediate and output comparison; successful mapped memory and interface
verification; timing/resource closure in the target flow; a functioning host/device
path; and reproducible measurements on a physical F2 device. None of these criteria
is implied by the current calibration trace, AXI simulation, generic synthesis, or
Cyclone V project status.

## Updated handoff state

`tools/run_scaled_checkpoint.py` runs a checkpoint prompt through the RTL simulator and reads generated token IDs from simulated external memory. A smoke with text prompt `Once` generated token 407 (`upon`) with 22,320 words checked. A two-token stressed run generated IDs [419, 432] with 2,499 words checked. This runner expects an already built simulator. Full details and paths are in the evidence logs. It does not provide an F2 shell or board connection.

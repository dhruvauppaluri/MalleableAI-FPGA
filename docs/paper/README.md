# Papers

Two papers from one project, aimed at different venues (owner, 2026-12-23). They must not be
the same paper sent twice: conferences generally refuse work under review elsewhere. Check
each call for papers for its rules on overlap, deadline and page limit before submitting.

| | Hardware paper | Scheduler paper |
| --- | --- | --- |
| Venue | FCCM | MLSys |
| Question | How fast can one HBM FPGA decode a small LLM bit for bit, and what limits it? | When does a learned scheduler with memory beat a fixed setting? |
| Contribution | Weight engine beside all 32 HBM ports, residual-corrected INT8 projection, timing closure at 250 MHz | Trade-offs measured on hardware, SSM scheduler, comparison with simpler models |
| Main evidence | Tokens/s, time per operation, FPGA resources, before and after the wide engine | Oracle gap, share recovered, latency under bursty requests |
| Depends on | The wide image running on the card | The hardware paper's measured costs, and a gap worth winning |
| Inputs | To be written after the card run | [ssm-scheduler/](ssm-scheduler/idea.md) |

The scheduler paper describes the accelerator briefly and cites the hardware paper. No result
is presented as new in both.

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
| Inputs | [hardware/](hardware/idea.md) | [ssm-scheduler/](ssm-scheduler/idea.md) |

## State on 2026-12-23

Both have a complete, compiled first draft: hardware about 6 pages and scheduler about 7.5 pages without
references. The manuscripts are not in this repository, because it is public and both venues review
double-blind. They are on the owner's computer in `build/papers/`, which git ignores. The logs here hold
every number they use.

The scheduler result is a tie: no learned model beats a one-line rule at scheduling, and the SSM ties a GRU
and a model without memory at guessing tokens. The paper's subject is therefore where a small model could
help, how much there is to win, and why simpler choices reach it.

## Venue facts, read on the official pages on 2026-12-23

| | [FCCM 2027](https://www.fccm.org/call-for-papers-2027/) | [MLSys 2027](https://mlsys.org/2027/calls/papers) |
| --- | --- | --- |
| Deadline | Abstract January 10, paper January 17, 2027, no extensions | **Closed on October 30, 2026** |
| Length | 8 pages (long) or 4 (short), without references | 10 pages, without references |
| Review | Double-blind | Double-blind |
| Overlap | Not under review or to appear elsewhere; cite similar work and state the differences | No substantial overlap with work under review or published |
| AI use | Disclose generated text, figures and code in the acknowledgments | Detailed disclosure required; papers written by an LLM alone are prohibited |

So the hardware paper comes first. The scheduler paper is a draft for the next MLSys or another
venue. These drafts are assisted by AI tools: the author has to check, rewrite and disclose
before submitting anywhere. This repository is public and carries the owner's name; for
double-blind review, link only an anonymized copy.

The scheduler paper describes the accelerator briefly and cites the hardware paper. No result
is presented as new in both.

# 08 · Vector outputs and precise faults

The scaled decoder shares the reciprocal across adjacent quantization, RMS
and attention outputs. SwiGLU uses independent table addresses and divisors.
RoPE rotates adjacent pairs in parallel. Fault masks preserve preceding
elements and suppress the failing and later elements.

Run `make -j2 test-v2-vector-outputs PYTHON=.venv/bin/python` and
`make synth-v2-axi`. Each width passed 600 arithmetic cases, 4,656 decoder
checks and directed faults, including every one of eight RMS and RoPE
positions. The [sweep](../evidence/vector-outputs/sweep.txt) covers 18
synchronizations with the same stalls and inputs. Sequence traffic stayed
at 9,408 read beats and 384 write beats.

| Vector lanes | Decoder cycles | Sequence wait cycles |
|---:|---:|---:|
| [1](../evidence/vector-outputs/lanes-1.txt) | 236,773 | 3,922 |
| [2](../evidence/vector-outputs/lanes-2.txt) | 180,098 | 5,414 |
| [4](../evidence/vector-outputs/lanes-4.txt) | 153,101 | 6,278 |
| [8](../evidence/vector-outputs/lanes-8.txt) | 139,885 | 6,743 |

The original four-lane fixture took 182,250 cycles. Shortening the
division pipeline alone gave 171,463. The [scalar reciprocal Qwen run](../evidence/vector-outputs/qwen-scalar.txt)
matched 5,288,030 words and took 19,570,023 cycles for feedback. The
regression launched for installment 7 exited successfully with 165 PASS
records. The wider decoder has its own full regression and real checkpoint
comparison in progress. Keep GPU or board rate claims out of these results.

At four lanes the scratchpad now has 12 read replicas instead of nine.
In the 8x16 product hierarchy Yosys reported 156 generic memory cells and
255 multipliers, up from 132 and 202 before widening. The product checks
passed. The legacy hierarchy still reports inferred latches. These counts
precede technology mapping. Verify BRAM, DSP and timing in Vivado before
selecting a board configuration. Next verify the Qwen counters, then
connect page translation to the existing sequence reader.

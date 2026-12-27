# ADR-0025: All heads of a layer in one attend

Status: on the card, measured on 2026-12-26 ([results](../v2/evidence/heads-together-20261226/README.md)). Cycle counts below are from simulation.

## Why

A traced decode step (two lanes, 128-wide heads, [phases](#measured)) shows what one `SEQ_ATTEND` costs: two cycles a past
token and about 211 that do not depend on the text. 38 align the query, 95 wait for the memory (once for the keys, once for
the values), 78 finish the sums, divide and write. The next head starts only after that. Eight heads a layer pay it eight
times, about 1,700 cycles of a layer's 23,500, although the parts use different hardware.

## Command

`SEQ_ATTEND` bits 119:116 hold the number of heads less one (they had to be zero). Head h + i reads its queries at `query + i q d`,
its shifts at `table + i d / 4` and writes at `output + i q d`, for q queries of d words. Every result is that of single
commands. More than one head needs the byte cache (ADR-0019) and sequence 0; anything else is refused.

## Hardware

- **State engine.** Entries of the byte cache are whole beats, so the requests of all heads form one stream. The reader takes
  the next request as soon as it has issued the last burst of the one before (`request_last` low); the order queue already
  keeps the beats in order.
- **Attention unit.** Three parts work at once: the query of the next head is scanned while keys arrive and aligned while
  values arrive; the head before is divided and written meanwhile. Rules that keep them apart:
  the aligned query changes only after the last key has passed; the sums of a head are read before the first value of the
  next can reach them; the writer has priority on the shift port.
- No multiplier is added.

## Measured

`rtl/attention/kv8_unit.sv` before the change, cycles a head: scan 8 + 12, align 8 + 10, keys 36 + n, wait 12, values 60 + n,
wait 20, divide 19, write 16 + 11, and 8 between commands (n past tokens; simulated memory latency 40).

Attention of one layer, two lanes, 8 key/value heads, cycles in simulation (`sim/spans_fixture.py`, `make test-f2-spans`):

| past tokens | image on the card | new unit, one attend a head | all heads in one attend |
|---:|---:|---:|---:|
| 2 | 1,688 | 1,248 | 483 |
| 43 | 2,440 | 1,952 | 937 |
| 83 | 3,080 | 2,592 | 1,577 |
| 163 | 4,360 | 3,872 | 2,857 |

What is left grows by 16 cycles a past token, the bytes themselves at one beat a cycle.

One layer of Qwen3-0.6B with joined passes, this and ADR-0026, together with an output head: 28,723 to 26,315 cycles for a
step of two tokens, 26,012 to 24,029 for the last. Results are the same bit for bit. These are simulated cycles, not board speed.
The timing of the new logic at 250 MHz is not known; the image on the card has 0.009 ns to spare.

# Which 8-bit part loses the math problems: rules

Written 2026-12-29 before any score below was seen. The GSM8K test part is used up ([README.md](README.md)) and is not touched here.
Source: the training part of GSM8K (`train.jsonl`, 7,473 problems), shuffled with seed 20261229.

| Part | Problems | Use |
|---|---:|---|
| look | 240 | anything, as often as needed |
| choose | 1,000 | to compare forms and choose a repair |
| confirm | 2,000 | once, for the repair chosen, the card's form and the original |

**Forms of the integer model**, all exact integer arithmetic: the card's form; the card's form with a cache of Q16 words; with the second
weight image; with the full head in place of the two-stage head; with all three.

**Two measures**
1. *Follow:* every form reads the original's own answers and predicts each next token. Loss over the original's, and same next token. Precise and
   fast; says which part disturbs the model most.
2. *Right:* every form writes its own answers, as in the test. This one decides.

**A repair counts** if on `confirm` the interval of its gain over the card's form lies above zero. Its cost in speed is stated with it.
All forms tried are reported.

## What `look` showed, 2026-12-29

Follow, over all 240 answers (51,963 tokens): loss over the original's, and same next token.

| Form | Loss | Same token |
|---|---:|---:|
| Card | +0.0160 | 97.1% |
| Card, second weight image | +0.0156 | 97.3% |
| Card, full head | +0.0160 | 97.1% |
| Card, cache of Q16 words | +0.0027 | 98.5% |
| All three | +0.0009 | 99.1% |

So the byte cache causes most of it. The arithmetic of its attention does not: exact scores and weights changed nothing (20 answers).

**Cause: a fault in `tools/calibrate_kv8.py`.** It wrote the shifts of keys *and* values in rotary order. The decoder reorders only queries and keys;
values keep the checkpoint's order (`compiler/scaled_integer.py`). Every value channel therefore had the shift of another channel: 6.1% of the value
channels went over their range, by up to 7.8 times, against 0.65% in the right order. The tool is corrected and `tests/test_calibrate_kv8.py` fails on the old order.

| Shifts, on 40 of the answers | Loss | Same token |
|---|---:|---:|
| Card | +0.0141 | 97.4% |
| Right order | +0.0049 | 98.3% |
| Right order, values one step coarser | +0.0080 | 97.9% |
| **Right order, widened by 42 development chats** (`tools/gpu/texts.json`) | **+0.0033** | **98.4%** |

## The repair, frozen before `confirm`

`docs/v2/evidence/cache-order-20261229/qwen3-0.6b-shifts.npy`: the old shifts with the values in the right order, each raised where the 42 chats need it.
Only constants change: no arithmetic, no program length, no chip image, so no cost in speed is expected; the card has not run it yet.
`choose` is not used, because there is one repair and nothing to choose. `confirm` runs once for the card's form, the repair and the original.
The original runs on an NVIDIA GPU this time, in float32 as before.

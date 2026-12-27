# Guessing two tokens ahead, with and without an SSM memory (2026-12-25)

Software only: no card, no RTL. A second network guesses the token after the first guesser's own guess. Four runs of
`optimizer/serving/ahead_train.py`, 12,000 steps each, two seeds, the same text and nearly the same weights (8.65 million), on the one-block
guesser retrained the same day. Held-out subjects. "New" and "own" are means over kinds of text; "own" is the model's own greedy writing.
Full reports: `runs.jsonl`.

Share of second guesses that are right, given a right first guess, and tokens a step with a third lane that looks ahead:

| Text | Two lanes | No memory, seeds 0 / 1 | SSM, seeds 0 / 1 |
|---|---|---|---|
| Old kinds | 1.646 | 0.630 / 0.635, 1.976 / 1.979 | 0.644 / 0.644, 1.987 / 1.985 |
| New kinds | 1.491 | 0.437 / 0.441, 1.692 / 1.694 | 0.457 / 0.462, 1.697 / 1.702 |
| Own writing | 1.532 | 0.468 / 0.469, 1.760 / 1.759 | 0.488 / 0.487, 1.768 / 1.766 |

The memory makes about 2 in 100 more second guesses right, in both seeds, and gives 0.4% more tokens a step on new kinds and on own writing.
It trained three times slower.

Gain over two lanes by what the third lane carries (`optimizer/serving/third_lane.py`, up to 20,000 positions a kind; no memory, SSM):

| Third lane | New kinds | Own writing |
|---|---|---|
| Always the first guesser's second choice | +7.1% | +6.6% |
| Always looks ahead | +13.4 to 13.6%, +13.7 to 14.1% | +14.8 to 14.9%, +15.3 to 15.5% |
| Looks ahead when the first guess leads the second choice by ln 2 | +15.8 to 16.1%, +16.1 to 16.4% | +16.6 to 16.7%, +17.0 to 17.2% |
| The likelier of the two | +16.9 to 17.1%, +17.1 to 17.2% | +17.4 to 17.6%, +17.8 to 18.1% |

The ln 2 rule was fixed before it was run. It needs only the first guesser's scores, and the second network can stay idle on about 40% of steps.

**Estimated worth.** From simulated cycles of the second lane, a third costs about 3.1% of a step and the second network up to 2.4%. With the
ln 2 rule the net gain without memory is about 11% on new kinds and 11.5% on own writing; the rule for building is 10%. It holds only
while the total cost stays under about 5.5%. These are estimates, not measurements, and leave out any loss of clock.

**What it takes.** A pass carries two positions in four input vectors (ADR-0020). A third needs six: about 1,024 more DSPs (50% to about 61% of the
chip), and a third vector side; the second took 78,205 LUTs. The present image has 0.009 ns to spare at 250 MHz.

**Decision proposed:** leave the SSM out; leave the third lane out of the interface 6 image; look again once that image is measured.

An earlier batch crashed on an index past the end of a training piece and gave equal time, not equal steps. It produced no results used here.

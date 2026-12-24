# ADR-0024: Pick the token without reading the whole vocabulary

Status: accepted, `PICK=1`. Exact in simulation of the whole design. [Measured on the card](../v2/evidence/two-lane-guesser-20261224/README.md), 24 December 2026: 1.17 times the speed.

## Why

Every step ends with a pass over the output head: 151,936 rows of 1,024 bytes for Qwen3-0.6B, one row a
cycle. With paired positions (ADR-0021) that is about a sixth of a step, only to find the largest entry.

Scoring a low-rank preview first and refining the best rows is known (SVD-softmax, 2017). What is
decided here is the form that fits this engine: fixed groups instead of a sort, and one command.

## Decision

`STREAM_GEMV_Q16` with address bit 4 set is a **pick**. It writes one word an input: the position of the
row that wins.

Rows are stored in a spread order. With G groups of 64, position 64 g + j holds token j G + g, so a group's
rows lie far apart in the vocabulary. Neighbouring tokens are often variants of one word, and groups
of neighbours lost the winner over ten times as often.

1. **Quick score.** Each row has 256 signed bytes: its product with a fixed 1,024 x 256 basis (the
   strongest directions of the hidden states), one step a column. The input is the hidden state in that
   basis, times the column steps, quantized to signed bytes. Four rows take one cycle. The score is the
   integer dot product; there is no row scale.
2. **Short list.** Of every group, in order, the two rows with the highest score (the lower position wins
   ties). With B the best score so far, this group included, a row stays if 4 score >= B or score = B.
3. **Exact score.** For each input, the rows on its list in the head's own INT8 rows and Q30 scales, with the
   rounding of ADR-0012. The highest value wins, the earlier position on ties.

Command fields: `rows` is G, at most 4,095; `columns` is the scratch address of the quick inputs, 64 words
each; `activation`, `step` and `tokens` describe the exact inputs as before; `output` is one word an input.
Memory at the address, an even beat: 16 G beats of quick rows, then for each position one beat with its scale in the
first word and one beat with its row. Two inputs at most; in twin mode one from each side. Results are written to both sides, as those of argmax are.

A table in memory turns the winning position into its token.

## Consequences

- The result can differ from the full head. By the exact rule (`optimizer/serving/head_study.py`), 4 of
  10,000 tokens of generated text changed and none of the 2,139 of the eight texts measured on the card; with the
  basis products in floating point, 7 of 30,000 from sources the basis was not fitted to. This is a change of the numeric
  contract for programs that use it: their reference applies the same rule, `ScaledIntegerDecoder.token`.
- The basis must be fitted to text like the text it serves. Fitted to English and code, it changed 8 of 160 tokens of a German text
  and one of a translation ([card runs](../v2/evidence/two-lane-guesser-20261224/README.md)). Fitted again on text balanced over nine languages and code, it
  changes 3 of 16,973 held-out positions, from 283, and 2 of about 4,800 tokens of the 30 card texts, from 15.
- Cost for that model: 37,984 beats, then two beats for each listed row, about 1,500 to 2,300 rows a position,
  in place of 152,530 beats. In simulation at full width with a vocabulary of 1,024 a step takes as long
  as with the full head, so the fixed cost is about that of reading 1,000 rows.
- Prompt positions before the last pick no token, so their steps no longer read the head at all.
- No row of the head may be missing from the order, so the vocabulary must be a multiple of 64.

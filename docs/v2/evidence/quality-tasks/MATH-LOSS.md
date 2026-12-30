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

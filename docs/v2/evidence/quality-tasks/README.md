# Standard quality tests of the integer model, 2026-12-29

Qwen3-0.6B as the card computes it (integers, byte cache, one weight image, two-stage head) against the original in float32.
Rules fixed before the tests were fetched: [RULES.md](RULES.md). Numbers: [results.json](results.json).

| Test | Items | Original | Integer | Difference, 95% interval |
|---|---:|---:|---:|---:|
| WikiText-2, perplexity (lower is better) | 297,984 tokens | 22.88 | 23.42 | +2.4% |
| ARC-Challenge, right | 1,172 | 37.7% | 38.6% | +0.9 points [-0.5, 2.2] |
| Global-MMLU-Lite, six languages, right | 400 questions, each in six forms | 36.8% | 38.3% | +1.5 points [0.3, 2.8] |
| **GSM8K, right** | 1,319 | **61.6%** | **56.5%** | **-5.2 points [-7.7, -2.7]** |

- **The integer model is worse at math problems in several steps.** 174 problems only the original solves, 106 only the integer model.
  By the rule, "no loss found beyond 2 points" holds for the choice tests and not for GSM8K.
- On running text it picks the original's next token in 92.6% of cases.
- The higher scores on the choice tests are not read as a gain: rounding is not expected to help, and scores near 38% separate two models only coarsely.
- In GSM8K both models wrote a number every time, and 15 answers of each were cut at 512 tokens. The integer model's answers are shorter (190 tokens
  against 214 on average).
- **The cause was found the same day:** cache shifts in the wrong channel order. With corrected shifts no loss is found on 2,000 other problems
  ([cache-order-20261229](../cache-order-20261229/README.md)). The table above stays as measured, with the old shifts.
- Guessing plays no part: it does not change the text.

# Guessers that adapt to the workload: log

The only source of numbers for this work. Each entry names its source: **card** (AWS F2, the card's own clock), **exact software** (integer reference) or
**float software** (states of the floating-point model). Failed and tied results stay in. The rules are in [MANIFEST.md](MANIFEST.md).

## E1. Does software take the card's steps? (2026-12-27)

`optimizer/serving/card_steps.py`: twelve fresh prompts, 160 tokens each, deployed guessers, against the card's runs of 2026-12-26.

| States | With copies: card / software | Without copies: card / software | Same step by step |
|---|---:|---:|---|
| Exact software | 1,057 / 1,050 | 1,142 / 1,137 | all 24 runs |
| Float software | 1,057 / 1,058 | 1,142 / 1,144 | about 73% of steps |

- Exact software gives every step of the card: position, tokens kept, kind and the sources of both lanes. Its count is lower because it leaves out the
  card's last step when that step only fetches the last token.
- Floating-point states change single steps but not the total (0.1% and 0.2%). The study may therefore use them.
- First attempt: the French text did not match. Its original reference was made with the two-stage head (ADR-0024), which picks another token at position 87; mine was
  not. Made again with the head's basis, all 12 references equal the originals word for word.

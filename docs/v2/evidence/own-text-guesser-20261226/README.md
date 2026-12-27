# A guesser trained on the model's own writing, on the card (2026-12-26)

The chip image is unchanged since [the final guesser of 2026-12-24](../final-guesser-20261224/README.md) (Qwen3-0.6B, 250 MHz, interface 5). Only the guesser's
weights differ. Both guessers have the same shape, word list length (8,192) and head basis, and ran in turn on each text in one session: 160 tokens a
text, three runs, median, time on the card's clock. All 168 results passed: every token equals the integer reference, which decodes greedily without guesses.

Tokens/s with copied guesses, all tokens of a group over all their time:

| Texts | No guess | Guesser of 12-24 | New guesser | New against old | Guesses right |
|---|---:|---:|---:|---:|---:|
| Twelve fresh prompts | 333.6 | 444.5 | **469.5** (1.41x) | +5.6% | 47% to 55% |
| Twelve prompts of 12-24 | 334.7 | 434.7 | **466.2** (1.39x) | +7.2% | 43% to 53% |
| Ten other kinds | 334.6 | 445.5 | **470.9** (1.41x) | +5.7% | 46% to 55% |
| Eight usual kinds | 325.7 | 491.4 | **490.9** (1.51x) | -0.1% | 65% to 65% |

- The fresh prompts (`tools/f2/prompts/fresh.json`) had been run in software with both guessers before this, never on the card and never for a choice of
  training or settings. No text of the first three groups got slower. Four of the eight usual texts lost 2 to 3%.
- "No guess" is from this session for the fresh prompts and from 2026-12-24 for the others, same image.
- Training: about 10 million more tokens, the model's own greedy answers in nine languages and passages, 20 minutes on a laptop GPU, one seed
  (`own_texts.py`, `stream_train.py`).
- `runs/TEXT-w2*.json` old guesser, `TEXT-s1*.json` new; `-nocopy` is the guesser alone, `-p1` no guess.

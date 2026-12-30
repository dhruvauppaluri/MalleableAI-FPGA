# Standard quality tests of the integer model: rules

Fixed on 2026-12-29, before any of these files was downloaded or any question seen. Later changes go to the end of
this page with a date and a reason.

## Question

How much quality does Qwen3-0.6B lose in the integer form that the card runs, on tests that others use? So far there is
only agreement on the next token (94.0%) and loss (+0.83%) over 6,706 predictions ([kv8-20261223](../kv8-20261223/README.md)).

## Models

- **Integer:** one signed-byte weight image, two-byte inputs, byte cache, two-stage head: what the card runs.
  `sim/batched_reference.py` computes it in software, bit for bit (`tests/test_batched_reference.py`; and 3,345 positions of
  real chats equal the reference that the card was compared with). Guessing does not matter here: it cannot change the text.
- **Floating:** the original checkpoint in float32, Hugging Face Transformers.

Nothing is tuned on these tests. The byte cache's shifts and the head's basis stay as they are on the card.

## Tests

| Test | Items | What is measured |
|---|---|---|
| WikiText-2 raw, test part | whole text in windows of 1,024 tokens, the incomplete last one dropped | loss, perplexity, same next token |
| ARC-Challenge, test part | all questions | share right |
| Global-MMLU-Lite, test part: English, Spanish, German, French, Portuguese, Chinese | all questions | share right, per language and together |
| GSM8K, test part | all questions | share right |

- Choices: `question`, lettered options, `Answer:`. No examples, no chat form. The answer is the letter with the least loss
  among the letters offered.
- GSM8K: chat form without thinking, no examples, greedy, at most 512 tokens. The answer is the last number of the text.
- Both models get the same tokens. Every question counts; none is dropped for being hard to read.

## What is reported

- For every test: both scores, and the difference with a 95% bootstrap interval over questions (windows for WikiText).
- "No loss found beyond 2 points" is said of a test only if the interval's lower end is above -2 points.
- All tests are reported, good or bad. Each is run once a model; a run is repeated only for a fault of the program, and
  the fault is written down here.
- These scores are not for comparison with published ones: prompts and the number of examples differ between papers.

The files themselves stay out of the repository; `results.json` keeps names, hashes and numbers.

## Changes and faults

- 2026-12-29, during the first run, before any score was looked at: the floating model's GSM8K run was stopped after 32 questions, because
  groups of 32 answers took more memory than the Mac has. The 32 answers stay; the rest runs in groups of 8.
- 2026-12-29, after the scores of the choice tests were seen: the interval for Global-MMLU-Lite over all languages draws the 400 questions, each with
  its six forms together. The languages hold the same questions (`sample_id`), so 2,400 separate draws would make the interval too narrow.

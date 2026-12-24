# ADR-0023: The accelerator guesses its own next token

Status: accepted; needs a build with `SIDES=2` and `BATCHED=1`. No hardware change of its own. [Measured on the card](../v2/evidence/two-lane-guesser-20261224/README.md), 24 December 2026: 479.1 tokens/s over eight texts, 485.3 with copied guesses, from 325.8 without guesses on the same image.

## Why

With two position lanes (ADR-0021) a step for a position and a guessed next one costs little more than
a step for one. Until now the guesses came from the host, and a program held the outcome of every guess,
which only works for a text that is already known. Guessing during generation needs a guess after
every step, and a choice of the next step from what the last one picked.

## Decision

**The guesser** is one small gated network, with the operations a decoder layer uses. After position p
it reads the final normalized hidden state h of p and the embedding e of the token picked there:

    x = norm(A h + B e)
    y = x + D (silu(G x) * U x)
    guess = the word with the largest entry of T norm(y)

A, B, G, U and D are square matrices of the model width, and T has a row for each word of a fixed list.
Numbers follow ADR-0012: rows of signed bytes with a Q30 scale, Q16 vectors, one 8-bit input part.
`compiler/guesser.py` is the exact reference.

The guesser may also read the state m after an inner decoder layer: x = norm(A h + B e + C unit(m)), where
unit scales m to a root mean square of one. The step normalizes m and rounds it to bytes when that layer
ends, on both lanes, and keeps those bytes for the guesser. It costs one more matrix pass.

**A live step** for position p runs p and p+1 on the two lanes, p+1 with the guess. It then runs the
guesser on both lanes at once: lane A after p, lane B after p+1. One weight pass serves both, so both
outcomes are ready before it is known whether the guess was right. The step stores four words at a fixed
address: the token and next guess of p, then those of p+1.

**The host** reads the four words after the step's SYNC. If the guess equals the token of p, both tokens
are kept, and the next step starts at p+2 from the second pair of words. Otherwise it starts at
p+1 from the first pair and overwrites the cache entry of p+1. The two starts differ only in the
address of one load. There is one compiled step for every position.

**Copied guesses.** The host also knows what followed the latest earlier occurrence of the text's last
words. It uses that word instead of the network's guess when at least two tokens matched and such copies
have lately been right more often (`compiler/copied_guess.py`). The second table has one more record,
which the host fills with the word's embedding, so it can guess any token.

## Choices

Validation texts, share of next tokens guessed right (`optimizer/serving/short_study.py`, one seed):

| Guesser | 1,024 words | 4,096 | 16,120 |
|---|---:|---:|---:|
| Width 336 | 57.0% | 58.3% | 58.7% |
| Width 1,024 | 58.1% | 59.6% | 60.3% |
| Width 1,024, without the picked token | 53.2% | 54.1% | 54.3% |

The third could share the pass that picks the token, over the whole vocabulary. The second costs about
nine thousand cycles more, near 1% of a step, and wins. With copies the validation texts take 1.61 tokens a
step, against 1.54 without (`optimizer/serving/mix_study.py`).

Inputs of the guesser, trained for about three minutes each on the same texts, share right on validation texts
with 4,096 words (one seed; positions are drawn at random here, so the first row is not the table above):

| Reads | Right |
|---|---:|
| Final state and picked token | 63.1% |
| and the state after layer 21 of 28 | 64.4% |
| and the states after layers 14 and 21 | 64.2% |
| and the previous final state | 62.2% |
| and all of these | 63.6% |

One inner state is enough. The extra inputs of the last two rows may need longer training.

Training that guesser (58,496 validation positions, one seed, `optimizer/serving/guesser_train.py`):

| Target | Time | Passes over the text | Right |
|---|---:|---:|---:|
| The word that was picked | 4 min | 6.6 | 64.4% |
| The same | 10 min | 16.4 | 63.5% |
| The model's probabilities for all words | 4 min | 4.4 | 64.3% |
| The same | 11 min | 12.4 | 65.5% |
| The same, with 916,076 more tokens of plain text | 22 min | 5.2 | 66.3% |
| The same | 60 min | 13.0 | 66.8% |

The first target overfits and the second does not yet. It also needs no greedy output of the model, so any text can serve.
The plain text is Python source files and the prompts themselves, without held-out sources.
On the eight card texts the last one takes 811 steps for 1,280 tokens without copied guesses (exact integers).

## A state-space memory in the guesser

Tried again at equal size (`guesser_train.py --memory ssm`: 256 diagonal states, 7,340,801 weights; without memory 7,342,081).
Same texts, target and training time in each pair. Held-out positions; intervals are 95% over held-out subjects. In software.

| Pair | Without memory | SSM | Difference in points |
|---|---:|---:|---:|
| 11 min, both on runs of 64 positions, two seeds | 64.9% | 64.0% | -0.86 (-1.09 to -0.62) |
| 30 min, both on runs of 64 positions, one seed | 66.0% | 66.6% | +0.57 (+0.26 to +0.89) |
| 60 min, broader texts, the first on single positions, one seed | 57.9% | 56.4% | -1.56 (-1.80 to -1.32) |

With the same sampling the memory ends slightly ahead after longer training. But it needs runs of neighbouring positions, whose
batches are less varied, and that costs more than the memory gives: the plain network trained on single positions is better in every
practical comparison. A memory would also have to be carried, and undone after a wrong guess, on the chip. Decision: no memory.
The last pair's intervals say nothing about other seeds.

## Broader training texts

The first guesser saw eight kinds of English request and Python source, and gained 1.47 times on such texts but 1.19 on others and
nothing in German. The final one also saw 537,203 tokens of answers to requests of many more kinds in nine languages
(`optimizer/serving/broad_texts.py`), 150 minutes of training in all, one seed. Its list has 8,192 words; 16,384 was no faster on the
development texts. Weights and list are data, so the chip image is the same.

| Card, guesser alone, against no guess | First | Final |
|---|---:|---:|
| Eight usual texts | 1.47x | 1.46x |
| Ten other kinds | 1.19x | 1.30x |
| Twelve new prompts, run once | 1.20x | 1.27x |

[All runs](../v2/evidence/final-guesser-20261224/README.md). Copied guesses add 0.03 to 0.05.

## Consequences

- Output tokens and cache entries are those of plain greedy decoding, whatever the guesses are.
- A wrong guess costs the difference between a pair step and a single one: 9% on the card.
- Each step waits for one host round trip.
- The guess is an entry of the word list. Its embedding comes from a second table with one record a word.

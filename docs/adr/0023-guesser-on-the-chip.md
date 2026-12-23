# ADR-0023: The accelerator guesses its own next token

Status: proposed; needs a build with `SIDES=2` and `BATCHED=1`. No hardware change.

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

## Consequences

- Output tokens and cache entries are those of plain greedy decoding, whatever the guesses are.
- A wrong guess costs the difference between a pair step and a single one.
- Each step waits for one host round trip.
- The guess is an entry of the word list. Its embedding comes from a second table with one record a word.

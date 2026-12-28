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

## E2. The texts (2026-12-27)

3,200 requests from patterns, answered greedily by Qwen3-0.6B in half precision on a laptop GPU: 482,000 tokens. The states pick the same token again for 99.8 to 99.95% of
positions. Answers cut at 224 tokens: 4% (json) to 57% (python). Looping answers: at most 4% (german). One of 800 test answers equals a training answer.

## E3. The arms on dev (2026-12-27, float software)

Tokens a step, mean of three seeds, 60 requests a workload. Written down before any test result. Every choice (rank, rate, steps, copy memory, lead threshold) was made on
these same requests, so the numbers flatter all arms that choose, most of all D and E, which choose among the most settings.

| Workload | A deployed | B copies kept | C word list | D low rank | E whole | F mixed | E over better of A, B | E over F |
|---|---:|---:|---:|---:|---:|---:|---|---|
| chinese | 1.620 | 1.712 | 1.736 | 1.742 | **1.800** | 1.729 | 1.051 [1.035, 1.067] | 1.041 [1.028, 1.053] |
| code | 1.817 | 1.986 | 2.008 | 2.020 | **2.081** | 2.036 | 1.048 [1.031, 1.063] | 1.022 [1.010, 1.033] |
| documents | 1.829 | 1.876 | 1.893 | 1.923 | **1.982** | 1.917 | 1.056 [1.040, 1.071] | 1.034 [1.019, 1.046] |
| german | 1.749 | 1.832 | 1.854 | 1.856 | **1.915** | 1.849 | 1.046 [1.033, 1.058] | 1.036 [1.025, 1.047] |
| json | 2.142 | 2.188 | 2.197 | 2.292 | **2.324** | 2.281 | 1.062 [1.045, 1.081] | 1.019 [1.010, 1.029] |
| maths | 2.313 | 2.350 | 2.384 | 2.478 | **2.519** | 2.439 | 1.072 [1.058, 1.087] | 1.033 [1.024, 1.042] |
| python | 1.934 | 2.166 | 2.174 | 2.196 | **2.224** | 2.202 | 1.027 [1.011, 1.043] | 1.010 [0.999, 1.022] |
| questions | 1.872 | 1.857 | 1.889 | 1.906 | **1.932** | 1.890 | 1.032 [1.021, 1.043] | 1.022 [1.016, 1.029] |

- E is the best arm everywhere. Four workloads (chinese, documents, german, maths) meet both 3% conditions, the smallest number that passes, three of them with less than one point to spare over F.
- Dev holds no unseen patterns, so the third condition is not tested here.
- Most of E's gain over A is available without training a guesser for each workload: F and the kept copies give a large part of it.

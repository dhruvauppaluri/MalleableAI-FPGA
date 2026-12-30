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

## E4. Gate 1 on test: failed (2026-12-27, float software)

Tokens a step, mean of three seeds, 100 new requests a workload, half of them from patterns that appear only in test. Trained again on the Mac with the settings chosen on
dev; test was used once. Record: `build/workload-guessers/out/test.json`.

| Workload | A | B | C | D | E | F | E over better of A, B | the same, unseen patterns | E over F | Counts |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| chinese | 1.540 | 1.572 | 1.608 | 1.591 | **1.648** | 1.596 | 1.049 [1.038, 1.060] | 1.037 | 1.032 [1.026, 1.040] | yes |
| german | 1.815 | 1.839 | 1.867 | 1.860 | **1.935** | 1.838 | 1.052 [1.042, 1.063] | 1.051 | 1.053 [1.044, 1.061] | yes |
| documents | 1.833 | 1.854 | 1.863 | 1.883 | **1.918** | 1.872 | 1.034 [1.022, 1.046] | 1.001 | 1.024 [1.013, 1.035] | no |
| json | 2.154 | 2.183 | 2.193 | 2.259 | **2.294** | 2.265 | 1.051 [1.037, 1.064] | 1.055 | 1.013 [1.005, 1.020] | no |
| maths | 2.259 | 2.295 | 2.309 | 2.309 | **2.357** | 2.295 | 1.027 [1.017, 1.038] | 0.994 | 1.027 [1.021, 1.033] | no |
| questions | 1.849 | 1.827 | 1.852 | 1.846 | **1.867** | 1.843 | 1.010 [1.002, 1.018] | 0.992 | 1.013 [1.006, 1.019] | no |
| code | 1.829 | 1.984 | 1.997 | 1.983 | 1.987 | **2.010** | 1.001 [0.985, 1.017] | 0.962 | 0.988 [0.976, 1.000] | no |
| python | 1.891 | 2.038 | 2.045 | 2.026 | 2.015 | **2.066** | 0.989 [0.976, 1.002] | 0.962 | 0.976 [0.964, 0.986] | no |

- **Condition 1 fails:** two of eight workloads, four needed. Condition 2 holds: no workload is slower than the deployed guessers.
- By the manifest, adapted guessers do not go to the card, and no learning hardware is designed.

Looked at afterwards, so a pointer and not a result. Gain over A, geometric mean of the eight workloads:

| | Seen patterns | Unseen patterns |
|---|---:|---:|
| B copies kept | +4.5% | +1.3% |
| C word list and copies, no training | +5.6% | +2.2% |
| D low rank | +7.0% | +1.2% |
| E whole guesser | +9.8% | +2.1% |
| F mixed training | +6.8% | +1.6% |

- Most of what training on a workload gives is tied to the patterns it saw. On unseen patterns it is no better than C, which trains nothing.
- The two workloads that count are the two that are another language.
- Copies kept across requests give most on code (+8.5%, unseen +7.2%) and python (+7.7%, unseen +5.1%), and cost on questions (-1.2%) and on unseen german patterns (-2.2%).
- Limits: requests from patterns, not from people; 240 training requests a workload; tokens a step, not tokens/s; the second guesser was not trained; the studies of going back and of
  update delay were not run.

## E5. Learning while serving (2026-12-28, train and dev only)

Question: can the first guesser get better while it is used, without a separate training run? Each request is guessed, then learned from: the soft rule of
`adapt_online.py` moves only the word scores towards the model's own probabilities. Exploratory: the variants were compared on dev, so the best one is flattered.
Tokens a step over the deployed guessers with each request's own copies (arm A), 60 dev requests a workload after 240 train requests. Scripts: `live/`.

- **Same:** has learned from requests of the same 20 patterns. **New:** has learned from half of the patterns, scored on the other half, no learning in between.

| | python | code | documents | questions | maths | json | german | chinese | mean |
|---|---|---|---|---|---|---|---|---|---|
| Same, copies kept, always on | +11.7 | +9.1 | +2.6 | −0.8 | +1.6 | +1.8 | +4.5 | +5.0 | +4.4 |
| New, copies kept, always on | −2.2 | −1.3 | −1.7 | −0.8 | −0.4 | −0.6 | −1.4 | −0.8 | −1.2 |
| Same, learning, rate 3e-4, every 16 tokens | +6.1 | +5.4 | +3.5 | +1.5 | +4.1 | +3.7 | +2.1 | +2.8 | +3.6 |
| New, learning, rate 3e-4, every 16 tokens | −0.4 | −0.6 | +0.0 | −0.3 | −0.7 | +2.5 | −0.4 | −0.1 | −0.0 |
| **Same, both, each must prove itself (0.7)** | **+11.5** | **+7.7** | **+3.7** | **+1.0** | **+4.2** | **+2.9** | **+3.4** | **+3.5** | **+4.7** |
| **New, both, each must prove itself (0.7)** | −0.3 | −0.4 | −0.2 | −0.1 | −0.2 | +0.9 | +0.1 | −0.2 | −0.1 |

- **Prove itself:** the kept copies are judged at every token, used or not, and join only while more than 70% of their recent guesses were right. The learned scores are used
  where they were right more often lately than the deployed ones.
- **Too fast a rate does harm.** One update a request at rate 1e-3 gains on repeated patterns but loses 2.1 to 5.3% on new ones (json +1.2%). One guesser at that rate serving all
  eight workloads in turn: from +3.3% (python) to −4.7% (german).
- Pulling the weights back to the deployed ones (1% a block, rate 1e-3) removes the harm and the gain.
- Repeated work is what gets faster. On new patterns nothing here makes the guesser better.

Not covered: fresh requests of real people, the combination on mixed traffic, the second guesser learning, INT8 rounding of small updates, and the card, where learning needs the
states read back (a compiler change) and the word scores rewritten. The kept copies need neither.

## E6. Kept copies on fresh coding sessions: FAIL (2026-12-28)

The test was fixed in `MANIFEST.md` before a session was written: 12 sessions on real Python files, 192 requests asked in two ways, 98,401 tokens scored.
Code: `compiler/copied_guess.py` (`CopyMemory`, `KeptCopies`), `optimizer/serving/coding_sessions.py`. Raw results: `build/workload-guessers/sessions/` (not in git).
Tokens a step over today's copies, 95% intervals over sessions:

| | apart (today 2.148) | worst session | chat (today 2.237) | worst session |
|---|---|---|---|---|
| Kept copies, always on | −0.8% [−1.3, −0.2] | −2.5% | −1.4% [−1.8, −1.1] | −2.7% |
| **Kept copies that prove themselves** (the one that counts) | **+0.2% [−0.3, +0.9]** | −0.5% | **−0.6% [−0.8, −0.4]** | **−1.3%** |
| The same, memory emptied before each session | +0.3% [−0.2, +1.0] | −0.7% | −0.4% [−0.6, −0.3] | −1.0% |

Needed: +3% on apart, interval above zero, no session below −1%. **It fails on all three.** There is no growth through a session or from the first six sessions to the last six.
The host's own time (about 10 us a step on the Mac, 0.3%) is not in these numbers and would make them slightly worse.

**Why** (`live/sessions_why.py`, `sessions_where.py`, `sessions_choice.py`; done after the result, so exploratory):

- Copies from the request itself already give +26% here (1.698 to 2.148 tokens a step). A request about code has the code in it, and an answer repeats it.
- An oracle that always knows whether to believe the request's own copy or the kept one gains only +2.8% (apart) and +1.1% (chat). So no proving rule could have passed.
- The proving rule also has a flaw: trust is earned on places where the request's own copy says the same. Judging only the places without an own copy gives +0.3% and 0.0%.
- **Live learning (E5's rule, unchanged) fails too:** +0.2% apart, +0.2% chat; with the kept copies +0.2% and −0.4%. The first guess is right more often (52.8 to 56.9% apart, 54.7 to 59.1%
  chat), but nearly all of that is where the copy is right already (50.3 to 57.4%). Where no copy exists it goes from 57.0 to 58.2%. Without any copies it would gain 3.5% and 3.3%.
- A perfect choice, step by step, between the guesses the card already has would give +7.3% and +7.1%. That is a ceiling which reads the answer; a real rule gets a part of it.

**What E5 showed was the templates.** Its requests came from 20 patterns a workload, so answers repeated each other. Real requests about different functions do not.

Limits: one small model, Python only, wordings written by hand, 320 tokens at most (46% of the answers were cut there). Nothing ran on the card.

**Decision:** neither goes on the card. `KeptCopies` stays in the code, tested but not used by default.

## E7. A narrower use, catching up, a list that follows the user, and switching to Spanish (2026-12-28, development)

On the 12 sessions of E6, which are development data from here on. Tokens a step over today, apart / chat. First guesser only. Scripts: `live/focus.py`, `lists.py`, `switch.py`.

| | apart | chat |
|---|---|---|
| Word list of python, code, documents, questions | −0.1% | −0.2% |
| Guesser trained on for those four (90,000 positions, 39 s) | −0.5% | −0.5% |
| The same, and trained on again on the user's earlier sessions after every third one (about 20 s each time) | +0.7%, by three sessions +0.3 +0.3 +0.9 +1.5 | +0.7%, −0.1 +0.9 +0.7 +1.4 |
| Deployed guesser, list takes in the words of the request | +0.6% | +0.5% |
| The same and the user's last 3,000 words | +0.9% | +0.8% |
| The same, and trained on from the deployed guesser on earlier sessions | **+1.6% [+1.1, +2.0]**, +0.7 +1.5 +2.2 +1.9 | **+1.3% [+0.8, +1.7]**, +0.6 +1.4 +1.2 +1.8 |

- 18% of the next words of these sessions are not in the deployed list. With the request's and the user's words in it, 2.5% are. The first guess is right 57 to 59% of the time instead of 53 to 55%.
- Narrowing the training to a kind of use does not help. Catching up on the user's own sessions does, and it grows.

**A programmer turns to Spanish** (60 requests, 11,872 tokens, after training on all 12 coding sessions; the deployed guesser was trained on these Spanish texts, which favours it):

| | all | requests 1 to 3 | 4 to 20 |
|---|---|---|---|
| List cut down to code, never changed | −6.9% | −10.2% | −8.1% |
| Tailored to the user, never changed | −2.0% | −3.1% | −3.2% |
| Tailored, words come back as they are used | +0.9% | −0.3% | +0.6% |
| The same, the deployed guesser kept beside it, each used while it is right more often | **+1.6%** | **+0.0%** | **+2.1%** |

## E8. A user memory: fails its rule; the training that came with it helps (2026-12-28)

`optimizer/serving/user_memory.py`, `user_sessions.py`. 420 simulated users for training (10,080 answers, 1.6 million tokens), 6,000 steps, both guessers trained along. Final test: 18 new users, 432 requests,
62,464 tokens, scored once with models frozen beforehand. Tokens a step in software, over today (1.989), 95% interval over users. Nothing ran on the card.

| Arm | Final 18 users | Worst user | Development 24 users | Coding sessions, apart / chat |
|---|---|---|---|---|
| Following list | +0.9% [+0.7, +1.0] | +0.1% | +1.0% | +0.7% / +0.5% |
| List, trained on, extra layer without memory | +3.1% [+2.6, +3.5] | +1.5% | +5.3% | +3.0% / +2.7% |
| List, memory kept | **+3.9% [+3.5, +4.3]** | −0.6% | +6.3% | +3.9% / +3.0% |
| The same, emptied at each request | +2.8% [+2.4, +3.1] | −2.7% | +5.0% | +3.0% / +2.3% |
| The same, another user's past | +4.0% [+3.6, +4.3] | −0.4% | +6.2% | +3.9% / +3.1% |

| Rule | Found | |
|---|---|---|
| 1. +3% over today, no user below −1%, last 4 requests not below −1% | +3.9%, −0.6%, +3.9% | pass |
| 2. +1% over the best arm without memory | +0.86% [+0.46, +1.21], one user −2.1% | **fail** |
| 3. Better than another user's past | −0.04% [−0.23, +0.15] | **fail** |

- **The memory does not learn the user.** Any past does as well as one's own. It fits the theory in the manifest: the prompt already holds what a greedy answer depends on.
- Emptying it costs 1.1%, but the model never saw an empty memory so often in training, so part of that is unfamiliarity and not value of the past.
- **Training both guessers on many realistic requests helps strangers:** +2.2% over the list alone. The earlier training on narrow uses (E7, −0.5%) had 90,000 positions and only the first guesser.
- The development scores are higher because those users share wordings and topics with training (38% of requests have a wording from training; 1.6% of 12-token runs of the answers, 11% in Spanish).

Limits: simulated users; the final ones share 8 groups of passages among them; researchers' notes are mostly software documentation; one training seed. The arm without memory still has 1.57 million weights
more than the deployed guesser, and their cost on the chip is not counted. The final users are used up.

**Decision:** the memory does not go on the card. Next question: how much of the +3.1% stays with a guesser of exactly the deployed size, which needs new weights only.

## E9. A guesser of the deployed size, trained on realistic requests: passes (2026-12-28)

`user_memory.py --kind none`: nothing added to the deployed shapes. Trained on E8's 420 users and general texts, half and half, 8,000 steps, then averaged 70/30 with the deployed guessers.
Test: 18 new users with nothing in common with earlier ones, 432 requests, 67,083 tokens, scored once with the model frozen. Tokens a step in software over today (1.977), 95% interval over users. Nothing ran on the card.

| | 18 new users | Worst user | Coders / researchers / chatters |
|---|---|---|---|
| Following list alone | +0.9% [+0.7, +1.0] | +0.2% | +0.9 / +1.0 / +0.7 |
| **New guessers and following list** | **+3.1% [+2.6, +3.6]** | +1.0% | +3.6 / +3.0 / +2.5 |

| Rule | Found | |
|---|---|---|
| 1. +2% over today, no user below −1% | +3.1%, +1.0% | pass |
| 2. +1% over the following list alone | +2.2% [+1.8, +2.6] | pass |
| 3. None of eight workloads more than 1% below today (development data) | lowest −0.2% (maths) | pass |

- The first guess is right 59.8% of the time instead of 54.5%.
- When users leave their usual kind (last 4 requests) the gain is +1.9%, in Spanish +1.4% [+0.1, +2.5].
- E8's bigger guesser was not better than one of the deployed size.
- Averaging with the deployed guessers keeps most of the gain and removes most of the loss elsewhere: maths −1.0% to −0.2% for this pair, −1.2% to −0.9% for the first.

| Development data | Users | Sessions apart / chat | Lowest of eight workloads |
|---|---|---|---|
| Trained, rate 1e-4 | +5.5% | +3.3% / +2.7% | −1.2% |
| Trained, rate 3e-4 | +5.6% | +3.2% / +2.8% | −1.9% |
| Rate 1e-4, 70% | +4.7% | +3.2% / +2.8% | −0.9% |
| Half general text | +5.4% | +3.6% / +3.0% | −1.0% |
| **Half general text, 70%** | +4.6% | +3.2% / +2.7% | **−0.2%** |
| 70% general text | +4.9% | +3.3% / +2.8% | −0.3% |

Limits: simulated users; rule 3 on data the choice was made on, about 60 texts a workload; one seed; floating point, not the card's integers; the following list needs rows of the table written between requests, whose cost
is not measured. The new users are used up.

**Next:** export to the card's integers and compare with the exact reference; measure the list's cost; then a card run, which needs the owner's yes.

## E10. The new guessers in the card's integers, and what the list costs (2026-12-28)

**Export.** `guesser_export.py export … --second` now takes both guessers from one file. It still makes the deployed `s3t-8192.npz` exactly. The new file `e9-8192.npz` has the same names, shapes and list.

**Exact integers** (`exact_users.py`: the exact guessers and the card's step rules; the model's states are floating point, rounded to Q16). Tokens a step over today, 95% interval over users:

| Development data | Today | Following list alone | New guessers, deployed list | **New guessers and following list** | The same in floating point (E9) |
|---|---|---|---|---|---|
| 24 users | 1.980 | +1.0% | +2.9% [+2.5, +3.3] | **+4.5% [+4.1, +4.9]** | +4.6% |
| Coding sessions, apart | 2.150 | +0.7% | +2.0% [+1.6, +2.4] | **+3.3% [+2.8, +3.7]** | +3.2% |
| Coding sessions, chat | 2.237 | +0.6% | +2.1% [+1.8, +2.4] | **+3.0% [+2.7, +3.3]** | +2.7% |

- No user is below today: the worst gains 2.3%, the worst session 1.2%.
- Eight workloads, deployed list: python +0.9, code +1.2, documents +0.5, questions +1.0, maths +0.6, JSON −0.1, German +0.3, Chinese +0.6%. JSON's interval is wide [−1.4, +1.0]. None is more than 1% below.
- 12 texts of the card with exact states: 1,050 steps today, 1,044 with the new guessers, 1,018 when the list also follows the prompt (+0.6% and +3.1%). Texts of other kinds gain little without the list.

**The list** (`compiler/guesser_list.py`). It changes only between requests, while the core is stopped, so no decode step waits for it. `patch` works out the bytes that differ. On a full-size Qwen3 program (1,168 MB) with 446 places
changed, the patched image equals a fresh compile byte for byte, commands included. The small-model test in `tests/test_guesser_list.py` checks the same, and going back.

| | Places changed over the deployed list | Bytes to write | Choose the list | Work out the bytes |
|---|---|---|---|---|
| Median request | 154 | 1.1 MB in 9 writes | 0.7 ms | 1.6 ms |
| Largest of 576 | 446 | 2.2 MB in 25 writes | 0.7 ms | 2.2 ms |

Times are from the Mac. They need the rows of all 151,936 words made ready once: 314 MB of host memory and about 2 s at start. From one request to the next of the same user the median is 131 places.
Writing is not measured. Earlier card runs loaded a whole program of 1.25 GB in 2.6 s, which would put 1.1 MB near 3 ms (**estimate**).

Limits: development data, on which the guessers were chosen; simulated users. A program still holds one prompt, so on the card today a new request loads the whole program anyway.

**Next:** the card run, whose rules are in the manifest. It needs the owner's yes. `tools/f2/users_card.sh` runs it and `tools/f2/list_cost.py` measures the writing.

## E11. On the card (2026-12-28 to 29)

Same image as three lanes. Rules: the manifest, "Card run of the new guessers". Every generated token of (a) and (b) equals the integer reference, over three runs each.

| Rule | Found | |
|---|---|---|
| 1. Every token equal | 66 texts, both arms, three runs | pass |
| 2. (a) 24 realistic requests, at least +3% | **523.2 to 545.3 tokens/s, +4.2% [+2.7, +5.7]**; 1,535 to 1,476 steps (expected +4.2%) | pass |
| 3. (b) 42 usual texts, not more than 1% below | 596.3 to 601.5 tokens/s, +0.9% [0.0, +1.8]; 3,582 to 3,550 steps | pass |
| 4. Changing the list, at most 5% of the first token's time | about 1.7%: choose 0.95 ms, work out 2.4 ms, write and read back 1.3 to 2.4 ms; first token 318 ms (median) | pass |

Of the 24 requests 21 are faster, one the same and two slower (−1.9%, −4.5%). Of the 42 texts the worst is −5.4% (physics), the best +8.1% (debate).

## E12. What more there is without a new chip (2026-12-28 to 29, development users)

Tokens a step over the new guessers with the following list, floating point (`live/juice.py`):

| Tried | Gain | |
|---|---|---|
| The list always holds the right word (ceiling) | +1.4% | two users; the list is nearly used up |
| Related words added to the list | +0.1% | |
| The list also changed during the answer | +0.0% | between requests is often enough |
| Another fixed threshold (×1.3 to ×1.7) | +0.2% | |
| Training on after every request, 1e-4 or 3e-4 | −0.2% to −4.4% | harmful |
| The same, gentle (3e-5, 10 steps) | 5 users +0.9% [+0.5, +1.1]; **17 others +0.2% [0.0, +0.5]** | did not hold up |
| The best kind of step always chosen (ceiling) | +8.0% | much more room here |
| **A table that chooses the kind of step** | **+1.0% [+0.8, +1.2]**, no user slower | table from the other half of the users |

**The table** (`StepRule` in `compiler/copied_guess.py`, made by `live/choice.py`). Today a step looks two words ahead when the guess leads its runner-up by ln 2, and otherwise holds a second candidate. The table also looks at how sure the
second guess is, whether the copied guess agrees, and whether copies did well lately. Each entry is the kind of step that kept the most tokens there. The card already returns all of this, so it is a host change only; it cannot change the text.

Exact integers on eight workloads the table was not made from (deployed list, development parts), tokens a step over today:

| | Python | Code | Documents | Questions | Maths | JSON | German | Chinese |
|---|---|---|---|---|---|---|---|---|
| New guessers | +0.9% | +1.2% | +0.5% | +1.0% | +0.6% | −0.1% | +0.3% | +0.6% |
| **With the table** | **+2.1%** | **+2.0%** | **+1.4%** | **+1.8%** | **+1.6%** | **+1.6%** | **+1.0%** | **+2.0%** |

The first version of this test showed +7.4%. That was a mistake: today's threshold was in the wrong unit, which made today look worse than it is (1.911 instead of 2.066 tokens a step).

## E13. How far the context goes (2026-12-29, on the card)

One long text cut to length, 64 more tokens, new guessers, three runs (`live_run open`, checked against the integer reference afterwards).

| Prompt tokens | 128 | 256 | 512 | 1,024 | 1,536 | 2,048 | 3,072 | 4,000 | 4,029 |
|---|---|---|---|---|---|---|---|---|---|
| Tokens/s | 567 | 523 | 479 | 387 | 339 | 315 | 219 | 170 | 182 |
| One step, ms (median) | 3.2 | 3.4 | 3.9 | 4.8 | 5.7 | 6.7 | 8.5 | 10.1 | 10.2 |
| First token, s | 0.11 | 0.23 | 0.49 | 1.13 | 1.94 | 2.89 | 5.28 | 7.97 | 8.13 |

- **No cliff.** A step takes 716,000 cycles plus 449 for every past token, a straight line within 0.3%. The past costs as much as all the rest at about 1,600 tokens. Tokens/s also depend on how well the text can be guessed.
- **What limits it:** 449 cycles are 16 a layer: the 2,048 bytes of keys and values of a past token at 128 bytes a cycle, the width of the path into the attention unit. The weights come at 1,024 bytes a cycle. HBM is neither full nor at its
  top rate, so a wider path would move the slope. That needs a new image.
- **The wall is 4,096 tokens**, prompt and answer together: the score memory of the attention unit has that many places. The compiler refuses more. HBM itself would hold far more.
- **The prompt suffers first:** 0.8 ms a token when short, 2 ms a token near the wall, because three prompt tokens share a pass and each pass reads the whole past.

## E14. Realistic sessions on the card (2026-12-29)

Six simulated people, 72 requests in order, 34 changes of subject. The list is made live from the prompt and the last 3,000 words, the card's own answers included. Rules: the manifest, "Realistic sessions and breaking tests on the card".

| Tokens/s | Requests | Today | New guessers, live list | **The same and the table of steps** |
|---|---|---|---|---|
| All | 72 | 538.9 | 562.1, +4.3% [+3.3, +5.3] | **565.8, +5.0% [+4.0, +6.0]** |
| Right after a change of subject | 34 | 542.9 | +3.8% [+2.2, +5.4] | **+4.7% [+3.0, +6.3]** |
| Same subject as before | 38 | 535.6 | +4.7% [+3.4, +6.2] | +5.3% [+4.0, +6.5] |
| Code | 15 | 536.8 | +5.8% | +6.9% [+4.9, +8.7] |
| Research | 16 | 496.6 | +4.7% | +5.2% [+3.6, +7.0] |
| Chat | 14 | 539.0 | +4.1% | +4.4% [+2.4, +6.3] |
| Spanish | 7 | 510.6 | +13.5% | +12.1% [+8.1, +16.5] |
| German | 5 | 516.7 | −0.6% | +0.8% [−1.9, +2.7] |
| JSON, maths (3 each) | 6 | 687.8, 731.6 | −1.3%, −1.5% | +2.1%, +1.1%, intervals over zero |

- **All three rules pass:** 72 texts, 9,816 tokens, all equal to the integer reference made afterwards; +4.3%; no loss after a change of subject.
- Every person gains, from +3.1% to +5.9%. The table adds 0.7% here, less than the 1% expected.
- Two runs of the same request differ by 0.03% (median) and 0.18% at most, so persons 1 to 5 ran once.
- Between requests 116 places change (median), 1.0 MB: 0.75 ms to choose, 2.6 ms to work out the bytes, 1.4 ms to write and read back, 4.7 ms in all (6.4 at most), against 167 ms to the first token.
- **The table was made from all 24 development users, and most of these requests are theirs**, so its 0.7% may flatter it. E12 (other half of the users, eight other workloads) and E16 are clean tests of it. The guessers were not trained on these
  requests but were chosen on them.
- Limits: simulated people, all from development data. The card still loads a whole program of 1.2 GB for every request, which is not in these numbers.

## E15. Trying to break it (2026-12-29, on the card)

`tools/f2/list_stress.py`, eight texts, 624 runs, 87,431 tokens, **no wrong token**; 271 MB of the guessers' memory read back equal to the host's copy.

| What was done to the list | Steps for the same text | Text |
|---|---|---|
| Lists of other people | the same | same |
| Every word of the answer taken out | +10% to +91% | same |
| Random bytes in every row of both guessers | +12% to +91% | same |
| The right rows again | exactly the first number | same |
| 60 changes of list in a row, a run after each | within 2 steps | same, memory equal |
| Stopped halfway through a change, and in the middle of a run | the same after a fresh start | same |

Tokens/s of this test are rough, because the host was preparing other programs at the same time, so the table counts steps.

16 minutes more, half with normal and half with random guesses, and a minute each with only right, only wrong, random and normal guesses: 900 runs, 116,690 tokens. With E15's attacks **1,524 runs and 204,121 tokens, none wrong**.

## E16. The table of steps on the 42 usual texts (2026-12-29, on the card)

A clean test: the table was not made from these. Three runs each, every token equal to the reference, the deployed list.

| | Today | New guessers | New guessers and the table |
|---|---|---|---|
| Tokens/s | 596.3 | 601.5, +0.9% [0.0, +1.8] | **605.6, +1.6% [+0.5, +2.6]** |
| Steps | 3,582 | 3,550 | 3,523 |

The eight texts of the headline number stay where they were (667.1, 664.5 and 666.9 tokens/s). The gain is on the other kinds, and above all where the list follows a person.

**Next:** keep the program on the card between requests (today every request loads 1.2 GB), so that a real chat can run; a wider path into the attention unit and a larger score memory if long contexts matter, which needs a new image.

## E17. Choosing the step by the odds of every guess (2026-12-29, development users)

E12 left +8.0% between today and always choosing the best step, of which the table takes +1.0%. This asked how much of the rest can be had. A small network on the host says how likely each candidate is, from 20 things it knows
(both leads, whether and how long a copy matched, how often each kind of guess was right lately), and the step with the most tokens expected is taken. It may also put a copy behind the network's guess, which the card can do and the
table cannot ask for. Each half of the 24 users is scored by a network made from the other half (`live/odds.py`).

| Tokens a step | | Over today |
|---|---|---|
| Today's threshold | 2.066 | |
| The table, on the card now | 2.086 | +1.0% |
| The odds, four sizes and lengths of training | 2.087 to 2.089 | +1.0 to +1.1% |
| The same, also told the true probability of every candidate, which the card does not report | 2.097 to 2.098 | +1.5% |
| Always the best step (ceiling, with the added kind of step) | 2.255 | +9.1% |

**Nothing left here.** The table already has what the card's scores tell. A chip that reported full probabilities would add about 0.5%. The rest of the ceiling is luck: which guess comes right cannot be known beforehand.
The earlier expectation of another 2 to 3% was wrong. More speed on the same chip has to come from better guesses, not from a better choice between them.

## E18. A program that stays on the card (2026-12-29, simulation)

[ADR-0028](../../adr/0028-resident-program.md). One program serves every request; the host adds the position to its commands and writes only new tokens. No RTL change.

- **On the simulated design** (`make test-f2-resident`): seven cases, among them the configuration of the card image, with and without stalls. Eight requests in a row on one load, one of them stopped early and one filling the cache:
  text, steps and every used cache place equal the reference. Wrong input is refused. In three cases a run is also given up halfway, and a new load recovers. (The first run of this suite was no run: make skipped its phony targets and reported success. Fixed, then run.)
- **At full size:** Qwen3 with 4,096 positions compiles once, in 33 s on the Mac (1,390 MB). In 99 parts of a program made for one prompt, every command is the same but for addresses, and what is read at those addresses is the same.
- **The host's work** (Mac): 4.5 microseconds to place a step, 2.3 ms to place the commands of a 1,000-token prompt.
- The older suites on the simulated design (`test-f2-three`, `test-f2-live`, `test-f2-spans`) still pass, 63 passes, and all host tests. `make test-rtl` as a whole was not run: no RTL changed.
- Not measured: anything on the card. Rules for that run are in the manifest.

## E19. The resident program on the card (2026-12-29)

`tools/f2/resident_card.sh`, code of commit 579f335, rules in the manifest ("A program that stays on the card").

| Rule | Found | |
|---|---|---|
| 1. Every token equal | 216 requests, 29,388 tokens; six chats, 3,795 answer tokens against the exact reference of whole transcripts; both arms of the chats agree | pass |
| 2. One load for everything | one load of 5.1 s for the 216 requests | pass |
| 3. Not more than 1% below 565.8 tokens/s | 560.5, −0.9% | pass, barely |
| 4. First token of later turns at least halved | **513 ms to 40 ms** (median of 72 turns; 1,378 to 55 at most): 25 of 519 prompt tokens are read | pass |

- First token of a request read from the start: 126 ms (median) with 5.6 ms for the list, against 159 ms before, and no load of 2.6 s and no compile before it.
- **Why 0.9% slower:** the same steps (4,947 and 4,946) but 8,000 cycles more in each: the host placed the commands of a step only after the step before had ended. It now places every step that may come next while the card works (`ahead` in `compiler/f2_card.py`).
- The live chat (`resident_run chat`) works: 534 to 644 tokens/s, first token 19 to 42 ms; it knows a name from two turns before, and no longer after `/new`.

## E20. Eighteen fresh people on the card (2026-12-29)

Rules, people and arms: the manifest. 234 turns, 31,873 tokens, all arms on the same image; evaluation `tools/f2/people_table.py`. Yesterday's guessers were timed again, because the first time another job of mine shared the host (526.2 instead of 530.2 tokens/s).

| Arm | Tokens/s | Tokens a step | Over no guesses |
|---|---|---|---|
| No guesses, one position a step | 317.2 | 1.000 | |
| Yesterday's guessers alone | 481.0 | 1.712 | 1.52x |
| Yesterday's guessers and copies | 530.2 | 1.902 | 1.67x |
| New guessers alone | 489.4 | 1.741 | 1.54x |
| and copies | 537.9 | 1.928 | 1.70x |
| and the live list | 545.7 | 1.955 | 1.72x |
| **and the table: all of it** | **549.7** | 1.971 | **1.73x** |
| all, without copies / without the live list | 508.3 / 542.1 | 1.807 / 1.945 | |
| all, list from the prompt alone / from another person | 548.8 / 542.6 | 1.968 / 1.946 | |

| | Question | Found | |
|---|---|---|---|
| P1 | Is the text ever changed? | nine arms and two pairs of guessers give the same tokens, and all 31,955 answer tokens equal the exact reference of the whole chats | holds |
| P2 | Faster for strangers? | +3.7% [+3.0, +4.4] over yesterday, every person at least +1.9% | holds |
| P3 | Is it this person's words? | own list over a stranger's +1.3% [+0.9, +1.7], over the fixed one +1.4% [+1.1, +1.8]; a stranger's over the fixed one +0.1% | holds |
| P4 | Does it learn words? | see below | holds |
| P5 | Better inside a chat? | over the guessers alone +8.5% in turn 1, +13.1 and +14.6% in turns 3 and 4; the difference is +4.5% [+2.0, +7.2] | holds |
| P6 | Does the past of earlier chats help? | +0.2% [+0.1, +0.3] | holds, but tiny |
| P7 | Does a change of subject hurt? | third chat +1.2% [+0.7, +1.6] over the fixed list, fourth +1.3% [+0.7, +1.9] | holds |

**P4: words that the deployed list lacks**, how often a step guessed them right, by how often the person had met them (typed or read):

| | never | once | twice | three times or more |
|---|---|---|---|---|
| Guessers alone, fixed list | 0 of 929 | 0 of 652 | 0 of 395 | 0 of 1,168 |
| Live list, no copies | 0 of 909 | 31% | 39% | 35% |
| Fixed list and copies | 0 of 934 | 33% | 36% | 51% |
| **Live list and copies** | 0 of 934 | **51%** | **63%** | **68%** |

- Absolute speed falls through a chat (593 to 471 tokens/s from turn 1 to 4), because a step reads the whole past. P5 is about the gain on the same text, not about tokens/s.
- What is learned are words and what followed them, in the host's memory, not weights. E5, E6 and E12 stay: training on while serving did not help.
- A whole turn takes 321 ms (median) with everything and 525 ms without guesses.
- Limits: people written by a language model, English for the most part; one model, one card, one sequence.

## E21. Latency, and the limit of the card (2026-12-29)

Rules: the manifest, "Latency and the limit of the card". Same people, same chip image. Every token of every arm the same as in E20.

| First token after the message is sent | First turn of a chat | Later turns |
|---|---|---|
| Median, `full` | 60 ms | 38 ms |
| Median, `typed`: read while typed | **4.9 ms** | **5.4 ms** |
| Slowest, `full` / `typed` | 182 / 5.1 ms | 59 / 9.1 ms |

- Both rules hold. The speed after the first token does not change (550.3 and 549.6 tokens/s).
- The word list and the copies are changed while the card reads the prompt, so adapting no longer delays the first token of a prompt that takes longer to read than the list takes to write.
- Limits: the typing was played back, each word waited for. The message was cut at its final tokens; a real half-typed word may cut differently, and the last one or two tokens are then read again.

| | Tokens/s | Tokens a step |
|---|---|---|
| Eighteen people, `full` | 550.3 | 1.971 |
| the same, every guess right: the limit of this image there | 837.9 | 2.983 |
| Eight tasks with foreseeable answers, `full` | 768.9 | 2.460 |
| the same, every guess right | 942.3 | 2.986 |

Single tasks of the eight, tokens/s (no guesses / full / every guess right): count to 60 374 / **907** / 983; repeat code 342 / 860 / 903; repeat text 366 / 842 / 937; rename in code 339 / 824 / 890; CSV to JSON 361 / 815 / 944; times table 371 / 769 / 975;
Markdown table 369 / 656 / 972; SQL inserts 362 / 563 / 950. They were chosen for being easy, and are the best case, not the usual speed.

**The card waited for the host.** Measured on the card's own clock, on a quiet host: 20,700 cycles (median, 2.7% of a step) lay between the end of a step and the arrival of the next commands; 11,200 (1.6%) now. (The first reading, 4%, was taken while other
jobs used the host.) The rule was "at most half of the 4%": 1.6% meets it as written, but the fair gain is from 2.7%, so by two fifths. The driver now looks a copy up in a few probes instead of 31 (same answers in
270,000 random comparisons), and leaves the bookkeeping, the completion times and the count of completed commands until the next commands are on their way. No check was dropped.

## E22. Averaged guessers, and all of it together (2026-12-29)

Rules: the manifest, "Averaged guessers and a shorter wait between steps". Tokens/s on the card, tokens over decoding time:

| | This morning's driver | Present guessers, new driver | **Averaged guessers, new driver** |
|---|---|---|---|
| Eighteen people, everything on | 549.7 | 556.0 | **557.6** |
| the same, guessers alone | 489.4 | 491.6 | 494.1 |
| the same, no guesses | 317.2 | 317.2 | |
| 72 requests of the sessions | 560.5 | 567.1 | **570.3** |
| 30 of the 42 usual texts (mean over texts) | 615.5 | 621.1 | **623.6** |
| Eight easy tasks | 768.9 | 778.2 | 774.0 |

- The averaged guessers replace the present ones, all three rules hold: no workload of the eight below yesterday's (+1.2% to +2.2%, exact integers; maths and Chinese gain a little less than with the present ones); on the card +0.29% [+0.12, +0.46] over the present
  ones, worst person -0.3%; the same tokens. It is a small gain: **training more of the same kind has levelled off.**
- **Another seed:** a pair trained from yesterday's with seed 3 (mixed with a fifth of yesterday's) gives +5.1, +3.5 and +2.9% on the three development sets, the present one +4.6, +3.2 and +2.7%. So the result does not hang on one lucky run. A third pair was lost at 4,200 of
  6,000 steps when the training machine shut its Linux down with my connection, was started again, and then stopped because the scores had levelled off.
- Over no guesses on the same image: **1.76x** [1.71, 1.81] over the people, worst person 1.61x.
- The 30 usual texts are those whose exact reference was on the instance; the other 12 (set D) were not run again. The eight texts of the published 667.5 are among the 30: they now give **674.1** (corrected the same day; this line first said that they had not been run).
- **Trying to break it:** 724 random requests in four runs (made-up tokens, texts read while typed and then changed, wrong word lists, stops, going back to the middle of a chat, up to 4,083 tokens of context), 20,465 tokens, every answer equal to the card without guesses.

## E23. Chats written by people, every part switched off in turn (2026-12-29)

Rules: the manifest, "Chats written by people", committed before the run (ae4a016). Final system, three runs of every arm, median run of each turn, tokens/s on the card. `docs/v2/evidence/public-chats/` has the runs, without texts.

| | 60 threads | over `plain` | 24 people | over `plain` |
|---|---|---|---|---|
| `plain` | 329.5 | | 360.0 | |
| `network` | 492.1 | 1.49x | 508.1 | 1.41x |
| `copies` | 546.1 | 1.66x | 554.0 | 1.54x |
| `list` | 552.7 | 1.68x | 557.8 | 1.55x |
| **`full`** | **557.3** | **1.69x [1.64, 1.75]** | **562.8** | **1.56x [1.50, 1.62]** |
| `full-copies` | 509.0 | 1.54x | 517.4 | 1.44x |
| `full-list` | 551.0 | 1.67x | 557.4 | 1.55x |
| `stranger` | 551.1 | 1.67x | 557.2 | 1.55x |
| `prompt` | | | 562.2 | 1.56x |

| | Rule | Result | |
|---|---|---|---|
| R1 | the text never changes | all arms and runs the same; 38,127 answer tokens against the exact reference, 0 wrong | holds |
| R2 | `full` over `plain` above 1.3 | 1.69x [1.64, 1.75] | holds |
| R3 | `full` over `network` above 0 | +13.2% [+10.0, +17.0] | holds |
| R4 | over `full-list` and over `stranger` | +1.1% [+0.8, +1.5] and +1.1% [+0.8, +1.5] | holds |
| R5 | `full` over `full-copies` | +9.5% [+6.7, +12.7] | holds |
| R6 | people: `full` over `prompt` | +0.10% [-0.04, +0.23] | **does not hold**, as expected |

- **I expected smaller gains than for the simulated users; the gain from adapting is the same (13%), and so is the speed.** The speedup is lower, 1.69x against 1.76x.
- **The gain from adapting is uneven.** English threads (25): +6.0% [+3.5, +9.5]. The others (35): +18.6% [+14.1, +24.0], since the guessers alone are weaker there. In Thai, and for the four Polish chats, the guessers alone are slower than no guesses.
  The split by language was announced, the two groups were formed afterwards.
- Every thread and person is faster than without guesses (threads 1.28x to 2.31x, people from 1.12x). Five of 60 threads are slower than with the guessers alone, by 1.8% at most.
- A person's earlier chats: nothing we can measure, with short chats and only four a person.
- **The counts include up to two tokens computed past the end of an answer**, as in all earlier entries. Without them: threads 554.3 against 327.1, people 560.0 against 357.5; the gains move by at most 0.4 points.
- Runs of one turn differ by 0.03% in the median, 0.2% at most. 193 of 276 answers stop at the cap of 160 tokens.

## E24. The corrected cache scales on the card, and what reviewers asked (2026-12-30)

Rules: the manifest, last section. Evidence: `docs/v2/evidence/corrected-card-20261230/`. Tokens/s here are **delivered** tokens; E23's table counts up to two tokens past the end (its delivered rates are in its last lines).

**1. The same 60 threads and 24 people.**

| | 60 threads, old scales | corrected | over `plain` | 24 people, old | corrected |
|---|---|---|---|---|---|
| `plain` | 327.1 | 327.1 | | 357.5 | 357.6 |
| `network` | 490.3 | 491.4 | 1.50x | 506.0 | 504.7 |
| `copies` | 543.1 | 541.1 | 1.65x | 551.2 | 546.4 |
| `list` | 549.8 | 548.8 | 1.68x | 554.9 | 551.3 |
| **`full`** | **554.3** | **554.3** | **1.69x [1.64, 1.75]** | **560.0** | **555.5** (1.55x [1.49, 1.60]) |
| `full-copies` | 506.9 | 510.7 | 1.56x | 515.2 | 516.0 |
| `full-list` | 548.1 | 547.5 | 1.67x | 554.6 | 550.2 |
| `stranger` | 548.2 | 547.5 | 1.67x | 554.4 | 549.8 |

R1 to R5 hold again (adapting +12.8% [+9.8, +16.3]; words +1.2% [+0.9, +1.6] over the fixed list and over a stranger's; copies +8.5% [+6.1, +11.4]). R6 does not hold again: +0.10% [-0.05, +0.25]. English +6.4%, the others +17.2%.

**2. All of GSM8K on the card.** 1,319 problems, 652.2 against 344.4 tokens/s: **1.89x** [1.89, 1.90], every problem faster (1.37x to 2.32x). The card's own answers score **60.0%**; the original 61.6% (-1.7 [-3.7, +0.5]), the old scales 56.5%
(+3.5 [+1.1, +5.9]). The interval leaves room for a loss of up to 3.7 points, so this is "no clear loss" and not "equal".

**3. Spec-Bench, all 480 questions, never seen before.**

| | `plain` | `network` | `copies` | `full` | over `plain` | over `network` |
|---|---|---|---|---|---|---|
| Chat of two turns | 308.8 | 511.7 | 533.7 | 544.2 | 1.76x | +6.3% |
| Translation | 362.9 | 498.2 | 512.6 | 529.6 | 1.46x | +6.3% |
| Summaries | 244.0 | 324.7 | 357.6 | 371.6 | 1.52x | +14.5% |
| Questions | 363.6 | 556.8 | 578.4 | 586.9 | 1.61x | +5.4% |
| Mathematics | 347.0 | 633.6 | 640.1 | 659.2 | 1.90x | +4.0% |
| Retrieval | 249.6 | 368.2 | 403.4 | 416.0 | 1.67x | +13.0% |
| **All** | 304.3 | 480.3 | 506.2 | **519.5** | **1.71x** [1.68, 1.73] | +8.1% [+7.1, +9.2] |

Every question is faster. Adapting gives less than in the real chats, most where the prompt holds the answer (summaries, retrieval).

**4. In software, corrected scales:** ARC 38.9% against 37.7%; Global-MMLU-Lite 38.1% against 36.8%; WikiText-2 perplexity 23.11 against 22.88 (old scales 23.42), the same next token at 94.0% of places (92.6%).

**5. Qwen3-1.7B on the same chip image** (ADR-0029, its feed-forward block in two halves). Ten texts, 1,600 tokens: 124.8 tokens/s without guesses, 133.8 with copied ones (1.07x [1.04, 1.10]). All 203.7 million checked words of the runs right, on the first attempt.
A step that also carries a guess takes 8.03 ms against 8.01. So guesses are almost free for the larger model, and what it lacks is guessers. The integer model picks the original's token at 98.2% of 1,610 places.

**6. Simulated users, day, easy tasks again:** users **545.3** tokens/s (was 554.9), 1.74x [1.69, 1.78] over 314.0, +11.3% over the guessers alone; the 72 requests of the day 575.6 (1.79x); the eight easy tasks 765.5 (2.15x).
The corrected model writes other texts, and these are a little harder to guess. First token 61 ms (first turns) and 38 ms (later ones), as before.

**7. Core power (wrong, see E27: the reading is a slow average that included idle time):** 21.9 W idle, 30.8 W without guesses, 32.5 W with everything on, on the first 300 problems of GSM8K. Per token 89 against 50 mJ, 44% less. This is the FPGA's core supply alone: no HBM, no board, no host.

**8. Speed against context,** six texts at each length, tokens/s:

| Tokens of prompt | 128 | 256 | 512 | 1,024 | 1,536 | 2,048 | 3,072 | 3,900 |
|---|---|---|---|---|---|---|---|---|
| `full` | 610 | 576 | 494 | 394 | 317 | 292 | 210 | 182 |
| `plain` | 348 | 320 | 279 | 222 | 184 | 157 | 122 | 103 |

The gain stays between 1.72x and 1.86x at every length; both arms slow down because each step reads the whole past.

**Mistakes of this session:** the first power run was given the wrong file of texts and stopped before measuring; repeated with nothing else changed. The first trial with Qwen3-1.7B did not compile (6,144 columns, the image takes 4,096), which led to ADR-0029.

## E25. The driver's bookkeeping on every possible outcome, and every position of the program (2026-12-30)

A reviewer asked for more than tests that happened to pass. Two checks in software, on a program of two small layers with the real compiler and driver:

- **`sim/bookkeeping_check.py`** runs the real driver and the real commands on a symbolic cache, where an entry is the text that it was computed from. It tries every sequence of outcomes of the steps
  (which guesses were right), over several requests in a row, each of which may leave the last text at any place. Up to four steps over two requests and up to three over three:
  467,216 requests, 1.26 million steps, every token kept and every entry read right. This covers the driver and the commands. That the circuit runs them as assumed is tested and not proved.
- **`sim/position_check.py`** compares what the host sends for a position with the commands compiled for that position: 32,753 parts, every legal position up to 4,096, all equal.

Four bugs were planted in the driver. Three were found. The fourth, forgetting that a lost place is free when the held text is noted, does no harm, because the list of loose places already covers it. The first three
are now a test (`tests/test_bookkeeping_check.py`).

**Also new, for the larger model:** the word list can be changed for models wider than one beat of 1,024 bytes; the patched program of a model of width 2,048 equals a fresh one byte for byte.
`people_run` has an arm `only-copies`: copied guesses and no network, with a token that never fits where there is nothing to copy.

## E26. Guessers for Qwen3-1.7B: the software check (2026-12-30)

Trained as the manifest says: 3 million own tokens, 25 minutes for each of the two networks, one seed. On held-out own texts the first guess is right in 51.0% of the places and the guess after it in 46.5% (mean of ten kinds of text;
English 59.8 and 55.6, Chinese 42.6 and 43.2). The first guess of the small model's networks, which saw about three times as many tokens, is right in 55.8%.

In exact integers, on 60 held-out texts of up to 128 tokens, tokens a step with a 95% interval over texts (`docs/v2/evidence/guessers-17b-20261230/software.json`):

| | tokens a step |
|---|---|
| the networks | 1.308 (1.284 to 1.335) |
| and copies | 1.423 (1.380 to 1.473) |
| and the word list that follows the text | 1.425 (1.383 to 1.477) |

The rule was 1.3 with copies and word list, so it goes to the card. The word list adds nothing here: the texts are short and stay with one subject. This is not a speed.

## E27. Qwen3-1.7B with its guessers on the card, copies alone, stages, and power again (2026-12-30)

The 60 threads of oasst1, up to 160 tokens an answer, three runs, 95% interval over people. Same chip image. Files: `docs/v2/evidence/guessers-17b-20261230/`. Table: `tools/f2/people_ratios.py`.

| Qwen3-1.7B | tokens/s | over `plain` | tokens a step |
|---|---|---|---|
| `plain` | 119.1 | | 1 |
| `only-copies` | 133.3 (130.0 to 137.0) | 1.12 (1.09 to 1.15) | 1.214 |
| `network` | 171.0 (166.5 to 175.1) | 1.44 (1.40 to 1.47) | 1.558 |
| `copies` | 186.5 (181.9 to 191.2) | 1.57 (1.53 to 1.61) | 1.701 |
| `full` | **188.1 (183.4 to 192.8)** | **1.58 (1.54 to 1.62)** | 1.715 |

**The rule holds:** 28,228 answer tokens, 0 different from the exact reference, and the interval of `full` over `plain` is above 1.3. Adapting gives 10.0% (8.0 to 12.3) over the networks alone. A step with guesses takes
9.09 ms against 8.35. The program is 2.7 GB and is built in 57 seconds.

**Copies alone, small model:** 374.2 tokens/s (359.4 to 390.9), 1.14x, 1.292 tokens a step, which is the 1.29 that was counted in software before. `full` in the same session: 554.2, 1.69x; `plain` 327.1. 24,081 answer tokens, 0 wrong.
The networks still ran, so the speeds of copies alone are lower bounds.

**Stages of a step, small model** (12 first turns, so short contexts): the layers 87.5%, the pick 7.0%, the guessers 5.5%. Cut around the attention instead: attention 8.4%. The extra SYNCs make a step 7% longer (3.34 against 3.12 ms).
The same trace of the larger model, which the manifest did not ask for, failed: the tool finds the pick by the mark of a two-stage head, and this model has a full one. Not repeated.

**Power: the figures of the last session were wrong.** The card's "last measured" is an average since its last reset, every 300 seconds, so readings after a change still hold the time before it. The old run took all its readings,
also those that still held idle time. Now each arm filled a whole window of 300 seconds, prompts included, on the 60 threads:

| | core | answer tokens/s with prompts | mJ a token |
|---|---|---|---|
| `plain` | 32 W | 298.5 | 107 |
| `full` | 33 W | 471.4 | 70 |

35% less, not 44%. The reading is in whole watts, so each figure may be off by half a watt, 1.6%. Idle with the core stopped: 19 W. FPGA core supply only. A power reading of the larger model did not fill a window and is not used.

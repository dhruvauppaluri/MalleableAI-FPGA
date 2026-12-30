# Guessers that adapt to the workload: experiment manifest

Fixed on 2026-12-27, before any training. Later changes go to the end of this page with a date and a reason.

## Question

Does fitting the guessers to one workload make the design faster on new requests of that workload than simpler measures do? If so, does the learning have to be on the chip?

## Workloads

Eight: python, code (other languages), documents, questions, maths, json, german, chinese. Mixed traffic interleaves them.
Requests and answers are written by Qwen3-0.6B itself (`optimizer/serving/workloads.py`); no personal text.

- 400 requests a workload, in time order: 60% train, then 15% dev, then 25% test.
- Split by subject: no subject is in two parts of a workload.
- Requests close to a prompt of `tools/f2/prompts`, or naming a held-out subject of the earlier training texts, are dropped (`own_texts.Filter`).
- Answers: greedy, at most 224 tokens.

The deployed guessers were trained on about 10 million tokens that the same model wrote. They already know this style, which makes a gain harder, not easier.

## Measure

Tokens a step over whole answers, by the rules of the card (`compiler/copied_guess.py`: `plan`, `outcome`), with copied guesses on. Every step costs
about the same (AUDIT.md), so this stands for tokens/s. States are those of the floating-point model. Also reported: share of first guesses right,
of runner-ups, of second guesses after a right first; share of tokens outside the list; chains and forks.

## Arms

| | Arm | Notes |
|---|---|---|
| A | Deployed guessers | baseline |
| B | A, copy memory kept across the requests of a workload | free, on the host |
| C | A, word list of the workload | from train tokens only, no training |
| D | C, low-rank change of `out`, rank 4, 8, 16 | merged into the word matrix |
| E | C, whole guesser trained on | same size and speed on the chip |
| F | E's recipe on the same number of tokens of *all* workloads mixed | is it the workload, or only more training? |
| G | One guesser trained on the workloads one after the other | shows forgetting |

D to F also run with B's copy memory. The second guesser follows only if the first one improves. Loss: the model's own probabilities over the word list.

## Rules

- Rank, rate, steps, copy rule and `lead_scale` are chosen on dev. Test is used once for each final arm.
- Three seeds (1, 2, 3). Differences are paired by request; 95% intervals from 10,000 bootstrap draws over requests, on the mean of the seeds.
- A profile is used only if it beats the deployed guessers on dev. Otherwise the workload keeps them (the fallback).

## Gate 1

Go on to the card only if, on test, the chosen one of C, D and E

1. has at least 3% more tokens a step than the better of A and B, **and** than F, with the interval above zero, on at least four of the eight workloads; and
2. after the fallback, makes no workload more than 1% slower than A.

If F wins, the result is a better guesser for everyone, without profiles.

## Also measured

- **Going back (A, B, A):** python, german, python, and documents, json, documents; each request is scored before it is learned from. With the workload named, with
  a simple rule that picks the profile, and with one shared guesser.
- **How soon an update must come:** the same updates applied after 1 token, 16 tokens, 1 request and 10 requests.
- **Sparse updates in fixed point:** on a wrong guess, add the state to the row of the right word and subtract it from the row of the guessed one.

## Hardware learning

RTL is designed only if updates after each token beat updates after each request by at least 3% tokens a step, **and** the host cannot do it: reading one state and writing two
rows takes more than 1% of a step on the card.

## Baseline commands

```sh
python -m optimizer.serving.card_steps build/guesser-data/s3t-8192.npz build/f2-g1/card build/f2-g1/refs/ref-*.npz \
    --checkpoint CHECKPOINT --float --native build/qwen_dot.so
```

## Changes

**2026-12-27, before any training.** Requests are no longer written by the model. A trial of 60 showed that Qwen3-0.6B writes vague ones ("Why is my Python code
failing?"), whose answers hold almost no code, so there would have been no workload to adapt to. Requests now come from 30 hand-written patterns a workload, filled with facts about the
subject. The answers are still the model's own.

Patterns make a workload more regular than a person's requests, which could flatter every arm that learns. Therefore:

- 10 of the 30 patterns appear only in test, on half of its requests. Results are given for seen and unseen patterns apart.
- Gate 1 has a third condition: on the unseen patterns alone, the chosen arm has at least as many tokens a step as the better of A and B in each workload that counts as passed.
- Arm B chooses its lead threshold on dev, as the trained arms do.

**2026-12-27, before any training (2).** The 3,200 requests are written (seed 7). About 40 patterns were reworded because the filter against the card's test prompts dropped
nearly every filling of them: it compares single words, and short requests share many. The requests that remain pass the unchanged filter. In maths, several patterns name no
subject, and 38 of its 100 test requests equal a training request except for the numbers; maths results on seen patterns therefore say little about new requests.

**2026-12-28, before any coding session was written.** Follow-up to E5 of the log: the copy memory with its proving rule, on fresh requests.

- **Rule, fixed:** `KeptCopies` of `compiler/copied_guess.py`: suffixes of 2 to 8 tokens shared between requests; the shared memory is judged at every token
  (trust = 0.9 trust + 0.1 right, from 0 at the start of each answer) and is used only while trust is above 0.7. Nothing is tuned on the new sessions.
- **Sessions:** 12, each on one real Python file: 6 of this repository, 6 of installed packages (one a package). Files and functions are drawn by hash, not by hand.
  A session is 4 functions with 4 requests each. The wordings are written by hand, and none is used twice in a session. Qwen3-0.6B answers greedily, at most 320 tokens.
- **Two ways of asking the same things:** *apart*, every request is new and has the function pasted in (an editor tool); *chat*, the 4 requests about a function are one
  conversation, whose earlier turns are in the prompt. In a chat today's copies already see the earlier turns, so this is the harder test.
- **Arms:** today's copies; kept copies always on; kept copies that prove themselves (the one that counts). The memory starts empty and goes on through all 12 sessions. Also
  reported: the memory emptied before each session, and the gain by place in the session.
- **Measure:** tokens a step as before, with 95% intervals from a bootstrap over whole sessions.
- **Pass:** at least +3% on *apart*, interval above zero, and no session more than 1% slower in either way of asking. *Chat* is reported whatever it is.

**2026-12-28, before the users were written or the model was trained.** A user memory: a small state-space model that reads the guesser's own mistakes.

- **Why it might work where two earlier ones did not (ADR-0023, two-ahead):** those read only the model's states, which the guesser has anyway. This one is told, after every word, what the
  guesser said and what was right, keeps that over requests, and is trained where copying has no right answer. In theory the past adds nothing the model's state does not
  hold, because greedy answers depend on the prompt alone. It can only help because the guesser is small. E7 shows that it does help a little (+1.7% over the same guesser without it).
- **Model:** four matrix memories with decay, from about 60 to 30,000 words. Keys come from the guesser's last vector, values from the right word and the mistake. Its output is added to the guess and is zero at the start of training.
- **Users:** simulated coders, researchers and chatters, many for training. Final test: 18 new users (6 of each kind), 24 requests each, on files, topics and wordings no training user has. The last
  4 requests of each leave the user's usual kind; for a third of the users they turn to Spanish.
- **Arms, all with today's copies:** today; the following list; the list and the guesser trained on with the same data and steps but **no** memory; the list and the memory, kept over the user's requests; the
  same emptied at each request; the same with another user's past. Settings are chosen on development users. The final test is used once.
- **Pass, all three:** (1) kept memory over today at least +3%, interval above zero, no user below −1%, and the last 4 requests together not below −1%; (2) over the best arm without memory at
  least +1%, interval above zero; (3) better than with another user's past, interval above zero. Intervals: bootstrap over users.
- **Frozen before the final users were scored (2026-12-28):** `users1-memory.pt` (sha256 ea5af94f…) and `users1-plain.pt` (be3983f4…): 420 users, 6,000 steps, defaults of `user_memory.py`, both guessers trained.
  `final.requests.json` is 18195a39…. No setting was changed after the development users were scored. There, over today: memory +6.3%, plain +5.3%; memory over plain +1.0% [+0.7, +1.2]; over another user's past +0.1% [−0.1, +0.3].
  So rule 1 is expected to pass, rule 2 is on the line and rule 3 is expected to fail.

## A guesser of the deployed size, trained on realistic requests

**2026-12-28, after E8, before the training ended and before the new test users were written.** E8's arm without memory gained +3.1% on strangers, but it had 1.57 million weights more than the
deployed guesser. This asks what is left with exactly the deployed shapes (`user_memory.py --kind none`), so that only weights change on the card.

- **Training:** the same 420 users, pool and 6,000 steps; both guessers. Two learning rates to begin with, 1e-4 and 3e-4. Choices are made on E8's development users and the 12 coding sessions of E6, both development data.
- **Test:** 18 new users (6 of each kind, 24 requests, the last 4 of a new kind, 6 of them Spanish) whose wordings, topics, packages, notes, names and threads occur with no earlier user. Scored once, with one frozen model.
- **Also checked, development data:** the development splits of the eight earlier workloads (Python, code, documents, questions, maths, JSON, German, Chinese), so that the users are not served at the cost of everything else.
- **Pass, all three:** (1) new guessers with the following list over today at least +2%, interval above zero, no user below −1%; (2) over the following list alone at least +1%, interval above zero;
  (3) none of the eight workloads more than 1% below today, with today's list. Intervals: bootstrap over users.
- A pass leads to an exact-integer export and a card test, not to a claim about tokens/s.
- **Frozen before the new users were scored (2026-12-28):** `mix-0.5-b70.pt` (sha256 2e4b670f9144a939…): `--kind none --share 0.5 --base-rate 1e-4 --steps 8000`, pool broad, more, third, texts and own-0-000…038,
  then averaged with the deployed guessers, 70% trained and 30% deployed (`live/blend.py`). `new.requests.json` is 25e3b9c4…. Chosen on development data only, among 10 candidates: four trained pairs and six blends.
  There: users +4.6%, coding sessions +3.2% / +2.7%, and the lowest of the eight workloads −0.2% (maths), so rule 3 is met. The first trained pair had failed rule 3 (maths −1.2%).

## Card run of the new guessers

**2026-12-28, before anything ran on the card.** Same chip image as [three lanes](../evidence/three-lanes-20261226/README.md) (interface 7); only data in the card's memory changes. Script: `tools/f2/users_card.sh`.

- **Texts:** (a) 24 requests, one of each E8 development user: user k gives request (7k + 3) mod 24, at most 160 generated tokens, never past the answer's end. (b) The 42 usual texts of the three-lanes evidence.
  Both are development data. The question is whether the gain found in software shows up as speed, not whether it holds for strangers; E9 answered that.
- **Arms, three runs each, median run:** today (`s3t-8192.npz`, deployed list) and new (`e9-8192.npz`). In (a) the new arm's list follows the user's earlier requests, in (b) it is the deployed list. Copies on in both.
- **Pass, all four:** (1) every generated token equals the integer reference; (2) on (a), tokens/s over today at least +3%, interval above zero (bootstrap over texts); (3) on (b), not more than 1% below today;
  (4) changing the list (choose, work out, write, read back) takes at most 5% of the time to first token, medians.
- **Expected** on (a), from the exact guessers on the very references of the run: 1,528 steps today, 1,467 new, +4.2% tokens a step [+2.7, +5.5]. So rule 2 should pass, but the margin is small.

## Realistic sessions and breaking tests on the card

**2026-12-29, while the first session ran and before any of its results were seen.** Sessions: `live/day.py`, seed 20261229, 6 simulated people, 12 requests each in order, 72 requests, 34 changes of subject (code, chat, research, Spanish,
German, documents, questions, maths, JSON, Chinese). Development data. Nothing tells the list the subject; it follows the prompt and the last 3,000 words, the card's own answers included.

- **Arms** (`tools/f2/day_run.py`): today; new guessers with the live list; the same with the table of steps. Person 0 runs twice; if two runs of a request differ by less than 1%, the others run once.
- **Pass:** (1) every token equals the integer reference, made afterwards; (2) new over today, all requests, at least +2%, interval above zero; (3) right after a change of subject not below today by more than 1%.
  The table has no rule of its own: expected about +1% on top.
- **Breaking tests** (`tools/f2/list_stress.py`, `stress.py`): any wrong token or a byte that reads back different is a failure.

## A program that stays on the card

**2026-12-29, before anything of it ran on the card.** Same chip image (interface 7). One program is loaded once ([ADR-0028](../../adr/0028-resident-program.md)). Script: `tools/f2/resident_card.sh`.

- **(a) Requests:** the 72 requests of the sessions above, in order, three rounds, on one load. New guessers, live list, table of steps. Every token against the exact references.
- **(b) Chats:** six scripted chats, 30 turns, with changes of subject (`live/talks.py`), at most 160 tokens an answer. Each runs with the conversation kept in the cache and with everything read again, three rounds, order swapped.
  Checked afterwards against the exact reference of the whole transcript.
- **Pass, all four:** (1) every token equals the reference and both arms of (b) agree; (2) one load for everything; (3) (a) not more than 1% below the 565.8 tokens/s of the sessions;
  (4) in (b), median time to the first token of later turns, on the host's clock and with everything included, at least halved by keeping the conversation.
- **Expected:** the first token of a new request about where it was (159 ms and the list, median), and no 2.6 s load before it.

## Eighteen fresh people on the card: what each part gives, and whether it adapts

**2026-12-29, before the card saw any of these people.** 18 people, 72 chats, 234 turns (`people/people-a.json`, `people-b.json`), written by two Sonnet agents that saw no earlier text of this project. Nothing was trained, tuned or chosen on
them, and nothing will be: guessers and table are the ones of E16. The third chat of every person is a change of subject, the fourth goes back. At most 160 tokens an answer, the card's own answers in the conversation. Script: `tools/f2/people_run.py`.

- **Arms**, all on the same chip image, in turned order: `plain` (no guesses, one position a step), `network` (guessers alone), `copies`, `list` (the list follows the person), `full` (and the table), the yesterday's guessers as `network` and `copies`.
  Controls of `full`: without the live list, without copies, list from the prompt alone, and **list from another person's talks** at the same place.
- Intervals: bootstrap over the 18 people, tokens/s on the card's clock.

| | Question | Holds if |
|---|---|---|
| P1 | Is the text ever changed? | every arm gives the same tokens, and they equal the exact reference |
| P2 | Is it faster for strangers? | `full` over yesterday's `copies`: at least +2%, interval above zero |
| P3 | Is it this person's words that help? | `full` over the list of another person, and over the fixed list: both intervals above zero |
| P4 | Does it learn words? | without copies: of the answer's words that the deployed list lacks, the live list guesses some, and more once a word was seen; the fixed list cannot |
| P5 | Does it get better inside a chat? | gain of `full` over `network` in turns 3 and 4 above that in turn 1, interval above zero |
| P6 | Does the past of earlier chats help? | `full` over the list from the prompt alone: interval above zero |
| P7 | Does a change of subject hurt? | in the third and fourth chats `full` not below `full` without the live list by more than 1% |

A question that does not hold is reported as such. Expected from E8, E12 and E14: P1 to P4 and P7 hold, P6 is near zero, P5 is open.

## Latency and the limit of the card

**2026-12-29, before any of it ran on the card**, though after the results of the eighteen people were seen (their texts, no choice made on them).

- **The adapting is hidden:** the word list and the copies are worked out and written while the card reads the prompt; only its last part looks at them (`Resident.ask`).
- **Read while typed:** the card reads a message about a word at a time as it is typed, each time as if it were sent there (`Resident.read`). Then only its last token is left. The typing is played back, each word waited for: a person needs
  far longer for a word than the card (about 1 to 3 ms a token). The clock starts when the message is sent.
- **Pass:** (1) every token as before; (2) the median first token of later turns with `typed` at most half of that without (40 ms).
- **The limit:** `ceiling` gives the card the right guess every time, from the known answer. It is the most this image can do, and never to be quoted as the speed of a task. `people/peak.json` has eight tasks chosen because their answers are
  easy to foresee (repeat, rename, convert, count): the best case of real use, to be quoted only as that.

## Averaged guessers and a shorter wait between steps

**2026-12-29, before the card saw these guessers or the final driver was timed.**

- **Guessers "average":** the mean of five pairs of weights, a fifth each: three pairs trained on users before (shares 0.5 and 0.3, and the longer training on the old mix), one trained today from another seed (`fresh-s3`: seed 3, rate 2e-4, share 0.4, 8,000 steps),
  and yesterday's pair. Chosen on development data only. A second new pair was stopped before its end: the scores had levelled off.
- **They replace the present ones if:** (1) by exact integers no workload of the eight is more than 1% below yesterday's guessers; (2) on the card, on the eighteen people, `full` is not slower than with the present ones; (3) every token is the same.
  The table of steps stays the one made for the present guessers.
- **The driver:** the same commands and the same tokens; passes if the wait between steps, on the card's clock, is at most half of the 4% before.
- Reported whatever comes out: tokens/s with the present guessers and the new driver, and with both changes.

## Chats written by people: the final system, with every part switched off in turn

**2026-12-29, before the card or any software saw these chats.** So far every user was written by a language model, the averaged guessers were adopted with a look at the eighteen people, and the full ablation ran only once and before the
final driver. This test closes all three. Source: OpenAssistant's oasst1 (Apache 2.0). `tools/f2/public_chats.py` chose the chats at random with one seed, by length alone; `docs/v2/evidence/public-chats/chosen.json` holds the ids. Nobody picked or
dropped a chat, and the mix of languages is the one of the source (25 of 60 threads and 26 of 96 chats are English).

- **Threads:** 60 conversations of three messages. In this source nearly every thread was written by several people, so a thread stands for a conversation and not for a person. The later messages answered someone else's answer and not the card's.
- **People:** 24 people, four chats each, one message a chat: the first messages of four trees that the person began.
- **System:** the averaged guessers, the present table of steps and driver, the same chip image. Nothing is changed after the first run. At most 160 tokens an answer, the card's own answers in the chat.
- **Arms**, in turned order, three runs of each: `plain`, `network`, `copies`, `list`, `full`, `full-list`, `full-copies`, `stranger`; for the people also `prompt`. The median run of each turn counts.
- **Intervals:** bootstrap over the 60 threads, and over the 24 people.

| | Question | Holds if |
|---|---|---|
| R1 | Is the text ever changed? | every arm and run gives the same tokens, and they equal the exact reference |
| R2 | Is it faster on real chats? | threads: `full` over `plain`, interval above 1.3 times |
| R3 | Does adapting help on real chats? | threads: `full` over `network`, interval above zero |
| R4 | Is it the words of this chat? | threads: `full` over `full-list` and over `stranger`, both intervals above zero |
| R5 | Do the copies help? | threads: `full` over `full-copies`, interval above zero |
| R6 | Do a person's earlier chats help? | people: `full` over `prompt`, interval above zero |

**Expected:** R1 to R5 hold, with smaller gains than for the eighteen people, since the messages are short (median 33 tokens) and many are in languages the guessers know less well. R6 does not hold or is near zero.
**Whatever comes out is reported**, by language as well, and the tokens/s of the threads go into the paper's abstract beside those of the simulated users, also if they are lower. The chats are used once and never for training, tuning or choosing.

## The corrected cache scales on the card, and what reviewers asked

**2026-12-30, before the card ran anything with the corrected scales.** The byte cache's value shifts were in the wrong channel order
([cache-order-20261229](../evidence/cache-order-20261229/README.md)). The correction changes the model's answers slightly, so every number that the paper states is measured again.
Only the shifts change: same chip image, guessers, table of steps, driver. Nothing is tuned on any text below.

1. **The 60 threads and 24 people again**, same arms, three runs, same six rules R1 to R6. They were used once before. They choose nothing here either: the scales were chosen on
   other texts, and both sets of results are reported, whichever is higher.
2. **All of GSM8K's test part on the card** (1,319 problems, answers up to 512 tokens), arms `plain` and `full`. Is the score of the integer model really the card's? Holds if
   every token equals the software model's. The score against the original's 61.6% is reported with its interval. The test part was seen once with the old scales; the correction
   was found and confirmed on other problems.
3. **Spec-Bench** (480 questions of six kinds: chat of two turns, translation, summary, questions, mathematics, retrieval), the usual test of speculation, arms `plain`, `network`,
   `copies`, `full`. Tokens/s by kind and over all, intervals over questions. Answers up to 512 tokens, context up to 4,096; questions that do not fit are left out and counted.
   Never seen by us before this run.
4. **Software, on the Mac:** ARC, Global-MMLU-Lite and WikiText-2 again with the corrected scales, one run each.

**Added 2026-12-30, after the first results of point 1 and before the card ran any of what follows:**

5. **Qwen3-1.7B on the same chip image** ([ADR-0029](../../adr/0029-split-feed-forward.md)), the ten requests of `tools/f2/prompts/other_kinds.json`, 160 tokens each, three runs, two lanes.
   There are no guessers for this model, so the arms are `plain` and `copies` (what followed the latest earlier place with the same ending of at least two tokens). The guesses are prepared from
   the finished text, looking only backwards, and compiled into the program: this measures the chip and not the live host. Holds if every token and the whole cache equal the exact reference.
   Seen before in software: it picks the original's next token at 98.2% of 1,610 places.
6. **The simulated users, the day of 72 requests and the eight easy tasks again** with the corrected scales, arms `full` and `plain` (users also `network`), one run each. They were all used
   before and choose nothing. This only renews the speeds and delays that the paper states.
7. **Core power** by the card's own sensor every 3 seconds: idle, then the first 300 problems of GSM8K with `plain` and with `full`. It is the FPGA's core supply alone, not the whole board.
8. **Speed against context** with the final system: six texts put together from our own passages, each cut to 128, 256, 512, 1,024, 1,536, 2,048, 3,072 and 3,900 tokens with the same question
   at the end, arms `full` and `plain`, up to 160 tokens, one run. Until now this was measured on one text with an older driver.

Whatever comes out is reported.

## Guessers for Qwen3-1.7B

**2026-12-30, before any training.** The open question of the last card session: does the whole system, and not only the engine, carry over to a larger model on the same chip image?

- **Texts:** 3 million tokens that Qwen3-1.7B writes itself (`own_texts.py`, seeds 17 and 18), with the filter that removes texts close to earlier data and to the prompts of `tools/f2/prompts`.
  The disk limits the amount: the states take 8 KB a token. The small model's guessers saw about 10 million, so somewhat weaker guesses are expected.
- **Guessers:** the same two networks at the model's width of 2,048, state after layer 21 as before. The first for 25 minutes, then the second for 25 minutes on the finished first. One seed. No search over
  settings: if a run fails by a defect it is repeated and noted in the log.
- **Development:** the part of the written texts that is held out by text. Reported: right first guesses, right second guesses, tokens a step.
- **Goes to the card if** software gives at least 1.3 tokens a step more than plain decoding's one, that is 1.3 in all, with integers and the chat-following word list and copies on.
- **On the card** (needs the instance, so the owner's yes): the 60 threads of oasst1 with `plain`, `network`, `copies` and `full`, at most 160 tokens an answer, three runs. Used before with the small model and they
  choose nothing here. Holds if every token equals the exact reference of Qwen3-1.7B, and `full` over `plain` has an interval above 1.3 times.

- **Table of steps** (added after training, before the software check gave any number and before the card run): `full` uses the table fitted for the small model's guessers, unchanged. Its thresholds are scaled to
  the new guessers' own scores when it is loaded. It is not fitted again. The software check has no table, so its number is for copies and word list alone.

Whatever comes out is reported.

### In the same card session: copies alone, and the stages of a step

- **Copies alone** (`only-copies`): both lanes hold copied tokens and no network's guess, on the 60 threads, with both models, three runs. The networks still run on the card, so a step takes as long as before: the
  tokens a step are those of copying alone, but the speed is a lower bound for a design that leaves the networks out. Both are reported that way. It answers how much of the speed-up needs trained networks.
- **Stages** (`tools/f2/three_trace.py`): the first 12 first turns of the threads, small model, with extra SYNCs around the pick and around the attention of every layer. The extra SYNCs change the time, so the total
  is reported beside the undisturbed one. Every text must stay the same.

**Result (E27):** holds. 1.58x (1.54 to 1.62), every token right; copies alone 1.12x on this model and 1.14x on the small one.

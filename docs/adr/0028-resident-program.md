# ADR-0028: A program that stays on the card

Status: accepted; run on the card on 2026-12-29 (interface 7, no RTL change), see E19 to E22 of the [log](../v2/workload-guessers/LOG.md).

A compiled program held one prompt. Every request therefore compiled for about a minute and loaded 1.2 GB in 2.6 s, although only the
prompt's tokens and the positions differ. That made a live chat impossible.

## Decision

`compile_scaled_decoder(..., resident=True)` makes a program without a prompt. Its commands only prepare the core. The rest are parts:

- three prompt positions; one prompt position; the last prompt position, which picks a token and makes the first guesses;
- a chain and a fork, each with and without filling the free place before it (ADR-0027);
- the starts of a step, which hold no position.

**A part runs at any position.** Commands name positions in three kinds of field: the cache place, the number of attended positions, and the addresses of
the rotary table and of the request's tokens. All are linear in the position. The compiler emits each part at three positions, takes the
change from the first two and refuses the program unless the third agrees (`position_template`). The driver adds position times change.

**The host writes the prompt** into a table in HBM, and each prompt part loads its own tokens. The rotary table holds all positions.

**The core is not reset between requests.** A full-history cache has no length: an append needs only a legal place, and an attend names how many
places it reads. A new request starts again at place 0, just as a step after a wrong guess goes back one or two places.

**The cache keeps the conversation.** `compiler/resident.py` remembers which tokens the cache holds. A request reads only what follows the longest
common beginning. One thing needs care: when the second candidate of a fork is right, two neighbouring places hold each other's position. A
request may not branch off between the two, so it goes back one more.

After an error the driver refuses further requests until the program is loaded again.

## Limits

- One conversation at a time is kept. Another one overwrites it.
- 4,096 places (score memory). A step may run up to two positions past the answer, so a prompt and its answer have 4,094.
- No counter snapshots; the times of the SYNCs remain.
- The word list changes between requests, or while a prompt is read; never while an answer is written.
- A message may be read while it is typed (`Resident.read`). What is typed otherwise later costs only the time.

## Checks

`tests/test_resident.py`, and `make test-f2-resident`: eight requests in a row on the simulated design without a new load (new, going on, one token, longer, the same again, left
in the middle, stopped, a full cache), text and steps equal to the reference, every used cache place equal, wrong input refused, and a run given up halfway.

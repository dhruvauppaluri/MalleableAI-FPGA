# One program on the card, eighteen fresh people, and the limit (2026-12-29)

Same chip image as since 26 December (interface 7, 250 MHz). Rules were committed before each run ([manifest](../../workload-guessers/MANIFEST.md)); findings, with what failed: [log](../../workload-guessers/LOG.md), E19 to E22.

| | Tokens/s |
|---|---:|
| Eighteen people, 72 chats, everything on | **557.6** |
| the same, no guesses | 317.2 |
| the same, every guess right: the limit of this image, not a speed anyone gets | 840.2 |
| 72 requests of the sessions | 570.3 |
| 30 of the usual texts | 623.6 |
| Eight easy tasks | 774.0 |

- First token of a later turn 38 ms, and 5 ms if the message is read while it is typed (typing played back).
- All 31,955 answer tokens of the people equal the exact integer reference, and so do the 72 requests and the 30 texts. The easy tasks were compared with the card without guesses only.
- 724 random requests meant to break it, up to 4,083 tokens of context: every answer equal to the card without guesses.
- The people were written by a language model. Mostly English. One model, one card, one conversation at a time.

`runs/`: every turn with its steps and cycles. `results-*.txt`: what the tools printed. `break.py`, `break-long.py`, `wait.py`: the attempts to break it and the wait between steps, as run (paths of that machine).
`people-table.txt`: the questions P2 to P7. In `results-last.txt` the first entry failed because the script did not fit the new driver; it was run again with the driver before (`results-end.txt`).

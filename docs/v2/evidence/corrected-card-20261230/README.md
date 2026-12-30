# The corrected cache scales on the card (2026-12-30)

Rules: `docs/v2/workload-guessers/MANIFEST.md`, "The corrected cache scales on the card, and what reviewers asked", written before each part ran. Results in words: `LOG.md` there, E24.
Same chip image as before (`malleable-v2-g1`), Qwen3-0.6B, corrected scales of [cache-order-20261229](../cache-order-20261229/README.md).

- `threads`, `people`, `gsm`, `spec`, `users`, `day`, `easy`, `context` (`.json.gz`): every run, without texts. `made` counts up to two tokens past the end of an answer; `answer` is the length of the answer.
  Delivered tokens are `min(made, answer - 1)`: tables with `python -m tools.f2.bench_table` need the texts, which stay out of the repository.
- `*-table.json`: rates of delivered tokens, gains with 95% intervals over the questions or users. `gsm-table.json` also has the score of the card's own answers (`other`: the software runs with the old scales and of the original).
- `software-tests.json`: ARC, Global-MMLU-Lite, WikiText-2 with the corrected scales.
- `qwen3-1.7b.json`, `qwen3-1.7b-shifts.npy`: the larger model (ADR-0029), ten texts, three runs each.
- `power.json`: watts of the FPGA's core supply every three seconds. The first eight readings of an arm are the way up and are left out of the means in the text.

Every answer token of all these runs was compared with the exact integer model by `tools/f2/check_batched.py`; the runs of Qwen3-1.7B by `tools/f2/run_card.py`, the whole cache included.

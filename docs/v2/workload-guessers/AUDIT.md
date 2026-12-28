# Guessers that adapt to the workload: audit

2026-12-27, at commit 7c41bdd. What the design has today, and what a guesser that learns during use would touch.
The experiment is in [MANIFEST.md](MANIFEST.md), the results in [LOG.md](LOG.md).

## The guessers

| | First guesser | Second guesser |
|---|---|---|
| Guesses | the token after the picked one | the token after that guess |
| Inputs | final state h, state m after layer 21 (unit RMS), embedding of the picked token | h, m, embedding of the *guess*, the first guesser's last vector |
| Square matrices, 1,024 x 1,024 | 6 | 7 |
| Word matrix | 8,192 x 1,024 | 8,192 x 1,024 |
| Bytes in HBM, scales included | 14,737,408 | 15,790,080 |

- Exact reference: `compiler/guesser.py`. Rows are signed bytes with one Q30 scale a row, vectors are Q16 (ADR-0012).
- The word matrix is `embedding[words] @ out`, multiplied out at export (`optimizer/serving/guesser_export.py`). A low-rank change of `out`
  therefore merges into it exactly in floating point, and is rounded to bytes afterwards like any other weight. No extra command is needed.
- Scores have no bias term in hardware.
- The word list is data: the 8,192 token ids, the guess table (8,194 records of 2,052 bytes, 16,814,088 bytes) and `live.words` on the host.
- Deployed: `s3.pt` and `t3.pt`, exported as `s3t-8192.npz`. Checked by comparing tensors. The training list has 16,384 words, of which the first 8,192 are used.

## From training to the chip

1. `states.py` or `own_texts.py`: texts and the model's states h and m, half precision, 4 KB a token.
2. `stream_train.py` (first guesser, needs CUDA), `ahead_train.py` (second, also runs on a Mac). The target is the model's own
   probabilities, taken from the state of the next position, so captured states bring their labels with them.
3. `guesser_export.py export`: tensors, word list, `lead_scale`.
4. `tools/f2/live_run.py prepare`: a whole program for one prompt. `Card.generate` loads all of it with the core in reset, then runs.

## Where an update would go

- Weights lie in the reordered region at the start of the image (`spread_ports` in `compiler/scaled_decoder.py`). The guess table and the gains lie
  after it, in plain order. Commands hold absolute addresses, but none depends on the values of the weights. *To be proven by a test.*
- Between requests the core is in reset, so new weights can be written there without a second copy.
- `lead_scale` turns score differences into logarithms for the choice of chain or fork. It must be fitted again when the scores change. The threshold is
  on the host (`TripleSteps.lead`).
- The host already takes part in every step: it picks the lanes, and writes a record to HBM for a copied guess.

## What the host can see

21 words a step: the tokens of three lanes, and each lane's guess, runner-up, lead and second guess. **Not** h or m. Capturing them takes `DMA_STORE`
commands at the start of `guess_two`, where both are in the scratch memory as bytes: 2 x 257 words a lane, 1,542 words a step. At one word a
cycle that is about 0.2% of a step of 787,000 cycles (*arithmetic, not measured*). It changes programs, not RTL.

## Room on the chip

DSPs 75.0%, LUTs 30.8%, UltraRAM 43.1%, block RAM 31.9%. Setup slack 0.000 ns at 250 MHz.

## Facts measured for this audit

**All kinds of step cost about the same.** Median cycles from the card's runs without copies:

| Texts | Chain, 1 / 2 / 3 kept | Fork, 1 / 2 kept | Tokens a step |
|---|---|---|---:|
| Eight usual | 803,960 / 803,430 / 790,634 | 794,253 / 787,358 | 1.971 |
| The other 34 | 779,310 / 776,904 / 772,359 | 780,440 / 777,306 | 1.722 |

So tokens a step decide the speed. With the outcome shares of those runs, 5 points more on the first guess give about 4%, 5 points on both
guessers about 5%, and 10% takes about 10 points on both.

**The word list leaves tokens out that can never be guessed.** Share of the model's own output that is in a list. "Own" is the 8,192 most frequent tokens of
half the texts of that kind, filled up from the training list, measured on the other half (halves by text, not by subject, so this is optimistic):

| Kind | Deployed 8,192 | Trained 16,384 | Own 8,192 |
|---|---:|---:|---:|
| English | 89.8% | 95.1% | 93.6% |
| Code explained | 86.6% | 92.3% | 91.1% |
| Code edited | 85.5% | 92.2% | 90.4% |
| Text to JSON | 99.9% | 100% | 100% |
| German | 84.6% | 93.9% | 95.8% |
| Spanish | 86.1% | 94.6% | 96.6% |
| Japanese | 82.6% | 92.9% | 96.3% |
| Russian | 81.0% | 91.5% | 96.9% |
| Chinese | 65.5% | 79.2% | 92.9% |

**Software predicts the card.** See LOG.md, E1.

## Unknown until measured

- Speed of the host link: loading 17 to 47 MB between requests, reading states back while the card decodes.
- What training on the instance's CPU does to the host loop, which polls the card.
- Whether live sessions need a program that serves any prompt. Today each prompt is compiled beforehand, which takes many seconds. Every live result will say so.

## Work of others

| | Learns | When | Several profiles | Counts the cost of updates |
|---|---|---|---|---|
| [Online Speculative Decoding](https://arxiv.org/abs/2310.07177) | draft model, by distillation | every 8 iterations | yes, by language or topic, with a router | left out of its speedup formula |
| [Aurora](https://arxiv.org/abs/2602.06932) | draft model, from live traffic | tens to hundreds of requests | no | in serving throughput |
| [Test-Time Speculation](https://arxiv.org/abs/2605.09329) | draft model, or an adapter a request | every round | no, reset at each request | wall clock, no breakdown |
| [OmniDraft](https://arxiv.org/abs/2507.02659) | draft model and an n-gram cache | not stated | a cache and an adapter a task, no router | not stated |

Learning online and one drafter a topic are therefore known. None of the four reports a test of going back to an earlier workload (A, B, A). This is from one
reading of four papers, partly through summaries; a real search comes before any claim.

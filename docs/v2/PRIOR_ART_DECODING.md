# Prior art for the decoding work (searched 2026-12-23)

Web searches, mostly abstracts and excerpts. Read the papers marked * in full before claiming a first.

| Part of this design | Known work | What is left to claim |
|---|---|---|
| Speculative decoding on an FPGA | SpecMamba (2509.19873, Mamba, trees); *"Boosting the Performance of Tree-Based Speculative Decoding of LLMs on FPGAs" (DATE 2026, 10.23919/DATE69613.2026.11539704), whose page describes drafting and verification in parallel on shared engines, aimed at weight bandwidth; HADES (2412.19925); DFVG and HeteroReason (2609.28717), FPGA with GPU | Not speculation on an FPGA as such |
| Draft from the model's hidden state | Medusa, EAGLE, multi-token prediction heads | Not the head |
| Drafting while verification runs | LoopMax (2612.11533), DLoop (2610.07659) | A guess for both outcomes in the weight pass of one step, so that no step waits for a draft: not found, not proof that it is new |
| Quick scores, then exact scores for a short list | SVD-softmax (2017), L2S (1810.12406), SlimSpec (2605.10453), SpecVocab (2602.13836), and several 2026 software projects | Doing it in the matrix engine, as one command: no hardware version found |
| Qwen3-0.6B on an FPGA | openTPU 21.6 tokens/s; Redwood (2608.26418) about 12 tokens/s; both on far smaller boards | Speeds are not comparable without the memory bandwidth of each board |

The safest claim is the whole loop: one stream of weights serves the token, the check of a guess and the next
guess for either outcome, with output that is word for word that of plain greedy decoding, measured on a card.
It still needs the measurement.

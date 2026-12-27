# The same model on a GPU

The comparison for the FPGA card: Qwen3-0.6B, greedy, one text at a time, the card's 42 texts (`texts.json`, token ids).
Time runs from the first new token to the last, as on the card. A step on the GPU is one captured graph.

| | Memory | Peak bandwidth |
|---|---|---:|
| F2 card, as this design uses it | HBM2, 32 ports of 32 bytes at 250 MHz | 256 GB/s |
| F2 card, its two HBM stacks | HBM2 | 460 GB/s |
| Tesla P100, 16 GB / 12 GB | HBM2 | 732 / 549 GB/s |
| GeForce RTX 5070 Ti Laptop | GDDR7 | 672 GB/s |

`decode_speed.py` measures speed, power and the bandwidth the GPU reaches. From the same steps in fp16 and fp32 it splits a
token's time into a fixed part and a part for memory, and so gives an estimate for the same GPU at the card's bandwidth.

Differences to state with any result: the GPU runs fp16, the card INT8 (half the bytes), so tokens can differ after some
steps (`same_as_card`). "int8, if as well used" assumes INT8 kernels as good as the fp16 ones. The GPU has no
guesser here, so compare it with the card's speed without guesses.

## Measured: GeForce RTX 5070 Ti Laptop, 26 December 2026

| Program | Weights | Tokens/s | Power |
|---|---|---:|---:|
| llama.cpp b13721 | Q8_0, 633 MB | 469 (median of 20, 448 to 509) | about 100 W |
| llama.cpp b13721 | F16, 1,192 MB | 262 | 104 W |
| `decode_speed.py` | bf16 | 168 | 102 W |

llama.cpp is the fair one: 8 bits as on the card, and software made for inference. It was `llama-bench` with 256 generated tokens
after no prompt, `-ngl 99 -fa 1`; it leaves out the choice of the token, which favours the GPU. An earlier short run gave 411 to 429.
Each run also had one sample of 0, a clock fault that is left out. The card does 348 tokens/s without guesses and 667 with
them. So this GPU is faster at plain decoding, with 2.6 times the bandwidth, and slower than the card with guesses. The GPU could guess too;
that is not measured.

No program can pass bandwidth / bytes per token: 404 tokens/s for this file at 256 GB/s. The card reaches 81% of its own limit (430).

On Hummingbird (P100, partition `96x24gpu4`; no jobs before 31 December 2026, 8:00):

    module load miniconda3 && conda create -n decode-speed python=3.11
    conda activate decode-speed && pip install torch --index-url https://download.pytorch.org/whl/cu126 && pip install numpy safetensors
    sbatch tools/gpu/hummingbird.sh CHECKPOINT results.json

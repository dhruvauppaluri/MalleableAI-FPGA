# Cheaper decode steps, 2026-12-23

Three changes to a decode step of Qwen3-0.6B, each checked for quality on the same unused texts:
the byte key and value cache ([ADR-0019](../../../adr/0019-byte-key-value-cache.md)), one weight image
instead of two, and four inputs a weight pass ([ADR-0020](../../../adr/0020-one-weight-image-four-inputs.md)).

## Quality

The integer reference, which the hardware matches bit for bit, against the floating-point model, with
every token of the text given. 14 documents not used before, 479 predictions each: eight
manual pages and six files of installed Python packages. The settings were fixed first; no setting was
chosen on these texts, and they are now used up. `quality-split.json` has names and hashes, not the texts.

| Variant | Same next token | Lowest document | Loss |
|---|---:|---:|---:|
| Before: two weight images, 32-bit cache | 96.75% | 94.99% | +0.16% |
| Byte cache | 94.80% | 90.81% | +0.56% |
| One weight image | 95.72% | 93.74% | +0.38% |
| Both | 94.01% | 91.44% | +0.83% |
| Limit | 90% | | +5% |

The shifts of the byte cache (`qwen3-0.6b-shifts.npy`) come from other texts
(`qwen3-0.6b-shifts.json`, `tools/calibrate_kv8.py`).

## Card, one weight image on the existing chip image

`card/qwen-32-32-single-pass.json`: the image of [f2-wide-20261223](../f2-wide-20261223/README.md),
unchanged, with a program that reads one weight image. 32 prompt and 32 generated tokens, three runs,
11,010,240 checked words, all equal to the reference.

| Program | First token | Between tokens, median | Decode |
|---|---:|---:|---:|
| Two weight images | 151.3 ms | 6.609 ms | 151.3 tokens/s |
| One weight image | 119.0 ms | 4.678 ms | **213.8 tokens/s** |

The byte cache and four inputs need a new chip image, which is being built. Until it runs, they
have simulation results only.

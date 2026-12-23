# F2 Stage 1b and 1c: synthesis results (2026-12-22)

Vivado 2025.2 out-of-context synthesis of `v2_axi_top` for `xcvu47p-fsvh2892-2-e`,
4 ns clock. **Post-synthesis estimates**: no placement, routing, shell or board run.
Host details are redacted. Full logs were not kept here.

| Run | RTL | WNS | Total violation | Failing endpoints | LUTs | FFs | BRAM tiles | URAM | DSP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1, baseline size | f5397c9 | -4.703 | -78,427 | 44,110 | 73,763 | 29,465 | 794.5 | 0 | 580 |
| [1b-baseline](1b-baseline/) | 902008e | -3.057 | -16,373 | 19,250 | 61,481 | 26,023 | 794.5 | 0 | 580 |
| [1b-baseline-hier](1b-baseline-hier/), `-flatten none` | 902008e | -3.286 | -18,207 | 19,913 | 61,423 | 26,352 | 794.5 | 0 | 580 |
| [1c-b-baseline](1c-b-baseline/) | 9e1fbc0 | -1.676 | -8,610 | 14,953 | 60,366 | 26,829 | 794.5 | 0 | 544 |
| Stage 1, Qwen3 size | f5397c9 | -6.856 | -425,979 | 199,917 | 538,642 | 114,442 | 1,354.5 | 0 | 964 |
| [1b-qwen-bram](1b-qwen-bram/) | 902008e | -3.448 | -31,890 | 30,722 | 220,905 | 40,436 | 1,354.5 | 0 | 964 |
| [1b-qwen-uram](1b-qwen-uram/) | 902008e | -3.612 | -20,624 | 22,259 | 221,384 | 39,912 | 586.5 | 96 | 964 |
| [1c-a-qwen-uram](1c-a-qwen-uram/) | 60d3f7b | -1.999 | -10,065 | 17,065 | 223,387 | 40,824 | 586.5 | 96 | 932 |
| [1c-b-qwen-uram](1c-b-qwen-uram/) | 9e1fbc0 | **-1.466** | -9,678 | 16,686 | 220,231 | 40,956 | 586.5 (29.1%) | 96 (10%) | 928 |

Qwen3 size is `tools/f2/qwen_ooc.tcl 8 128 4096` with 0 (`bram`) or 1 (`uram`) as the
fourth argument. The 1c trees were synthesised before their commits; `rtl.sha256` lists
the sources, and the 1c-b list was checked against 9e1fbc0. Both 1c-b runs use the same sources.

`path_families.txt` ranks path groups by their worst slack. The 40,000-path dumps
behind them are not stored.

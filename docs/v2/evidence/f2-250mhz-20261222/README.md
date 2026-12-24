# 250 MHz routing evidence, 2026-12-22

`v2_axi_top` alone, out of context, on xcvu47p-fsvh2892-2-e with Vivado 2025.2: Qwen3
size (`tools/f2/qwen_ooc.tcl 8 128 4096 1`), 4 ns clock, 1 ns port delays. Not the F2
shell, not an image, not a board run. Host names and home paths are redacted.

| Folder | Commit | After | WNS | Failing endpoints |
|---|---|---|---:|---:|
| `stage1n-routed` | 2835e48 | routing | **+0.006 ns** | 0 of 462,802 |
| `stage1o-routed` | 5a877a0 | routing | **-0.363 ns** | 4,807 |

`rtl.sha256` lists the source hashes of the passing build. The slr report was written
after placement; the others after routing. Checkpoints stay on the build host.

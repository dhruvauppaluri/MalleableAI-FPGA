#!/usr/bin/env bash
# Run Vivado out-of-context synthesis of v2_axi_top, then package the results as
# redacted evidence, commit them on a new branch and write a patch.
#
#   tools/f2/run_synth.sh LABEL [synth.tcl options]
#
# Examples (see docs/v2/F2_RUN_PROMPTS.md):
#   tools/f2/run_synth.sh baseline
#   tools/f2/run_synth.sh hier -flatten none
#   tools/f2/run_synth.sh lanes8 -generic LOCAL_WORDS=12288 -generic HEAD_DIM=8 -generic VECTOR_LANES=8
#
# Needs Vivado on PATH (source the Vivado settings64.sh first). Nothing here
# uses AWS APIs or costs anything beyond the time the instance is running.
# Output: build/f2/LABEL/ (full logs, reports, checkpoint),
#         docs/v2/evidence/f2-LABEL-DATE/ (redacted, committed),
#         build/f2/LABEL-DATE.patch (send this file back).
set -euo pipefail

label="${1:?usage: tools/f2/run_synth.sh LABEL [synth.tcl options]}"
shift
repo="$(git rev-parse --show-toplevel)"
cd "$repo"
stamp="$(date -u +%Y%m%d)"
work="$repo/build/f2/$label"
evidence="docs/v2/evidence/f2-$label-$stamp"
command -v vivado >/dev/null || { echo "vivado is not on PATH (source settings64.sh)"; exit 2; }
mkdir -p "$work"

commit="$(git rev-parse HEAD)"
dirty=""
if [ -n "$(git status --porcelain -- rtl compiler sim tools/f2 Makefile)" ]; then
    dirty="yes"
    echo "warning: RTL, compiler, sim, tools or Makefile have uncommitted changes; the evidence will say so"
fi

(cd "$work" && vivado -mode batch -source "$repo/tools/f2/synth.tcl" \
    -log synth.log -journal synth.jou -tclargs -out "$work" "$@")

summary="$work/summary.txt"
{
    echo "label: $label"
    echo "date_utc: $stamp"
    echo "commit: $commit"
    echo "uncommitted_changes: ${dirty:-no}"
    echo "synth.tcl options: $*"
    [ -f "$work/run.txt" ] && cat "$work/run.txt"
    echo
    echo "== utilization (synthesized, whole design)"
    grep -E '^\| *(CLB LUTs|CLB Registers|LUT as Memory|LUT as Logic|Block RAM Tile|RAMB36/FIFO|RAMB18|URAM|DSPs)\*? *\|' "$work/utilization.rpt" || true
    echo
    echo "== timing (post-synthesis estimate; no placement)"
    grep -E -m1 '^Setup ' "$work/timing_summary.rpt" || true
    grep -E -m1 '^Hold ' "$work/timing_summary.rpt" || true
    echo
    echo "== synthesis messages worth reading"
    echo "RAM not inferred (Synth 8-4767): $(grep -c 'Synth 8-4767' "$work/synth.log" || true)"
    echo "RAM inferred as block RAM (Synth 8-3971): $(grep -c 'Synth 8-3971' "$work/synth.log" || true)"
    echo "DSP warnings: $(grep -ci 'dsp' "$work/synth.log" || true) lines mention DSP"
} > "$summary"

redact() {
    sed -E \
        -e "s/$(hostname)/<host>/g" \
        -e "s#/home/$(id -un)#/home/<user>#g" \
        -e 's/\b([0-9]{1,3}\.){3}[0-9]{1,3}\b/<ip>/g' \
        -e 's/\bi-[0-9a-f]{8,17}\b/<instance-id>/g' \
        -e 's/[0-9]+@[A-Za-z0-9._-]+/<license-server>/g' \
        -e 's/(Host *: ).*( running)/\1<host>\2/'
}

mkdir -p "$repo/$evidence"
for f in summary.txt run.txt utilization.rpt utilization_hierarchical.rpt ram_utilization.rpt \
         timing_summary.rpt timing_top10.rpt synth.log; do
    [ -f "$work/$f" ] && redact < "$work/$f" > "$repo/$evidence/$f"
done
cat > "$repo/$evidence/README.md" <<README
# F2 synthesis: $label ($stamp)

Vivado out-of-context synthesis of \`v2_axi_top\` for the VU47P on an AWS F2 instance.
Synthesis only: no placement, routing or board run. Host, license server and IP details are redacted.

- Commit: \`$commit\`${dirty:+ (uncommitted changes in rtl, compiler, sim, tools or Makefile at run time)}
- Command: \`tools/f2/run_synth.sh $label $*\`
- Parameters, tool version and source list: \`run.txt\`
- Key numbers: \`summary.txt\`
- Full log: \`synth.log\`; reports: \`utilization*.rpt\`, \`ram_utilization.rpt\`, \`timing_*.rpt\`

Interpretation is left to the reviewer; compare against \`../f2-ooc/\` (the 2026-12-03 baseline).
README

git add "$evidence"
branch="f2/$label-$stamp"
git checkout -q -b "$branch" 2>/dev/null || git checkout -q "$branch"
git add "$evidence"
git commit -q -m "Record F2 synthesis: $label ($stamp)" || true
patch="$repo/build/f2/$label-$stamp.patch"
git format-patch -1 --stdout > "$patch"
echo
cat "$summary"
echo
echo "Evidence committed on branch $branch."
echo "Send this file back: $patch"

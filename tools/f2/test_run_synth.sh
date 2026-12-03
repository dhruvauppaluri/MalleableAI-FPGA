#!/usr/bin/env bash
# Exercise tools/f2/run_synth.sh with a fake `vivado`: checks the summary, the
# redaction of host, license server and IP details, the commit and the patch.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$(cd "$here/../.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
repo="$tmp/repo"
mkdir -p "$repo/tools/f2" "$repo/docs/v2/evidence" "$repo/rtl" "$tmp/bin"
cp "$here/run_synth.sh" "$here/synth.tcl" "$repo/tools/f2/"
git -C "$repo" init -q
git -C "$repo" config user.email test@example.com
git -C "$repo" config user.name test
echo "// rtl" > "$repo/rtl/a.sv"
git -C "$repo" add -A && git -C "$repo" commit -q -m init

cat > "$tmp/bin/vivado" <<FAKE
#!/usr/bin/env bash
# parse -tclargs -out DIR
while [ \$# -gt 0 ]; do if [ "\$1" = "-out" ]; then out="\$2"; fi; shift; done
mkdir -p "\$out"
cp "$src/docs/v2/evidence/f2-ooc/utilization.rpt" "\$out/"
cp "$src/docs/v2/evidence/f2-ooc/utilization_hierarchical.rpt" "\$out/"
cp "$src/docs/v2/evidence/f2-ooc/timing_summary.rpt" "\$out/"
echo "part xcvu47p" > "\$out/run.txt"
{ echo "Host: $(hostname) running ubuntu"; echo "license 27000@lic-server.example.com"; echo "ip 10.1.2.3 instance i-0123456789abcdef0";
  echo "WARNING: [Synth 8-4767] Trying to implement RAM 'x' in registers"; echo "INFO: [Synth 8-3971] block ram"; } > "\$out/synth.log"
FAKE
chmod +x "$tmp/bin/vivado"

out="$(cd "$repo" && PATH="$tmp/bin:$PATH" tools/f2/run_synth.sh demo -generic LOCAL_WORDS=8192)"
echo "$out" | grep -q "Evidence committed on branch f2/demo-" || { echo "FAIL: no commit message"; echo "$out"; exit 1; }
ev="$(ls -d "$repo"/docs/v2/evidence/f2-demo-*)"
grep -q "Worst Slack" "$ev/summary.txt" || { echo "FAIL: timing line missing from summary"; cat "$ev/summary.txt"; exit 1; }
grep -q "CLB LUTs" "$ev/summary.txt" || { echo "FAIL: utilization missing from summary"; exit 1; }
grep -q "Synth 8-4767): 1" "$ev/summary.txt" || { echo "FAIL: RAM warning count"; cat "$ev/summary.txt"; exit 1; }
if grep -rE "$(hostname)|lic-server|10\.1\.2\.3|i-0123456789abcdef0" "$ev"; then echo "FAIL: unredacted detail in evidence"; exit 1; fi
grep -q "<license-server>" "$ev/synth.log" && grep -q "<ip>" "$ev/synth.log" && grep -q "<instance-id>" "$ev/synth.log" \
    || { echo "FAIL: redaction markers missing"; cat "$ev/synth.log"; exit 1; }
patch="$(ls "$repo"/build/f2/demo-*.patch)"
fresh="$tmp/fresh"
git init -q "$fresh"
git -C "$fresh" config user.email t@e.com && git -C "$fresh" config user.name t
git -C "$fresh" am -q "$patch" || { echo "FAIL: patch does not apply"; exit 1; }
test -f "$fresh/$(cd "$repo" && git diff-tree --no-commit-id --name-only -r HEAD | grep README.md)" || { echo "FAIL: patch content"; exit 1; }
echo "PASS: tools/f2/run_synth.sh summary, redaction, commit and patch (fake Vivado)"

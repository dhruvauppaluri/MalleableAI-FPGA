#!/usr/bin/env bash
# Exercise tools/f2/synth.tcl against stubs of the Vivado commands: checks the
# option handling, that every RTL source named in the Makefile exists, and the
# exact synth_design command. This does not test Vivado itself.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/stub.tcl" <<STUB
set ::calls {}
foreach c {read_verilog read_xdc set_param synth_design report_utilization report_ram_utilization
           report_timing_summary report_timing write_checkpoint version get_ports} {
    proc \$c {args} {
        lappend ::calls "[lindex [info level 0] 0] \$args"
        if {[lindex [info level 0] 0] eq "version"} { return 2025.2 }
        return {}
    }
}
set argv \$::env(STUB_ARGS)
source $here/synth.tcl
foreach c \$::calls { puts \$c }
STUB
run() { STUB_ARGS="$1" tclsh8.6 "$tmp/stub.tcl"; }

out="$(run "-out $tmp/a")"
echo "$out" | grep -q "synth_design -top v2_axi_top -part xcvu47p-fsvh2892-2-e -mode out_of_context -flatten_hierarchy rebuilt -generic LOCAL_WORDS=12288 -generic HEAD_DIM=8" \
    || { echo "FAIL: default command"; echo "$out"; exit 1; }
test "$(echo "$out" | grep -c '^read_verilog')" -ge 15 || { echo "FAIL: too few sources read"; exit 1; }
for f in $(echo "$out" | awk '/^read_verilog/{print $NF}'); do
    test -f "$f" || { echo "FAIL: missing source $f"; exit 1; }
done
grep -q "create_clock -name clk -period 4.0" "$tmp/a/clock.xdc" || { echo "FAIL: clock"; exit 1; }

out="$(run "-out $tmp/b -flatten none -no_timing_driven -clock_ns 3.3 -generic LOCAL_WORDS=16384 -generic VECTOR_LANES=8")"
echo "$out" | grep -q -- "-flatten_hierarchy none -generic LOCAL_WORDS=16384 -generic VECTOR_LANES=8 -no_timing_driven" \
    || { echo "FAIL: overridden command"; echo "$out"; exit 1; }
grep -q "period 3.3" "$tmp/b/clock.xdc" || { echo "FAIL: clock override"; exit 1; }
grep -q "generics LOCAL_WORDS=16384 VECTOR_LANES=8" "$tmp/b/run.txt" || { echo "FAIL: manifest"; exit 1; }

if run "-bogus" >/dev/null 2>&1; then echo "FAIL: unknown option accepted"; exit 1; fi
if run "-flatten sideways" >/dev/null 2>&1; then echo "FAIL: bad -flatten accepted"; exit 1; fi
echo "PASS: tools/f2/synth.tcl option handling and source list (stubbed Vivado)"

# qwen_ooc.tcl must drive tools/f2/synth.tcl (not an old copy) and set the
# dissolve limit that lets the `weighted` accumulator elaborate.
sed -e "s|^source $here/synth.tcl\$|source $here/qwen_ooc.tcl|" "$tmp/stub.tcl" > "$tmp/qwen_stub.tcl"
grep -q 'qwen_ooc.tcl' "$tmp/qwen_stub.tcl" || { echo "FAIL: qwen stub"; exit 1; }
qrun() { STUB_ARGS="$1" tclsh8.6 "$tmp/qwen_stub.tcl"; }
out="$(qrun "8 128 -out $tmp/q -clock_ns 5.0")"
echo "$out" | grep -q "synth_design -top v2_axi_top -part xcvu47p-fsvh2892-2-e -mode out_of_context -flatten_hierarchy rebuilt -generic LANES=16 -generic MATRIX_COLUMNS=8 -generic LOCAL_WORDS=65536 -generic HEAD_DIM=128 -generic SCORE_WORDS=4096 -generic SEQ_LAYERS=28 -generic STREAM_BYTES=128 -generic STREAM_TOKENS=4 -generic VECTOR_LANES=4 -generic LEGACY_OPS=0 -generic HBM_LANES=8 -generic SCRATCH_ULTRA=0" \
    || { echo "FAIL: qwen command"; echo "$out"; exit 1; }
echo "$out" | grep -q "^set_param synth.elaboration.rodinMoreOptions {rt::set_parameter dissolveMemorySizeLimit 200000}" \
    || { echo "FAIL: qwen dissolve limit"; echo "$out"; exit 1; }
grep -q "period 5.0" "$tmp/q/clock.xdc" || { echo "FAIL: qwen clock passthrough"; exit 1; }
out="$(qrun "8 128 4096 1 -out $tmp/u")"
echo "$out" | grep -q -- "-generic SCRATCH_ULTRA=1" || { echo "FAIL: scratch ultra"; exit 1; }
if qrun "8 128 4096 2" >/dev/null 2>&1; then echo "FAIL: bad scratch ultra accepted"; exit 1; fi
if qrun "3" >/dev/null 2>&1; then echo "FAIL: bad lane count accepted"; exit 1; fi
if qrun "1 32 -generic X=1" >/dev/null 2>&1; then echo "FAIL: qwen -generic accepted"; exit 1; fi
echo "PASS: tools/f2/qwen_ooc.tcl drives synth.tcl with the Qwen3 generics (stubbed Vivado)"

# Qwen3-sized out-of-context synthesis of v2_axi_top (65,536 scratch words,
# 128-component heads, 28 sequence descriptors).
#
#   vivado -mode batch -source tools/f2/qwen_ooc.tcl -log synth.log -journal synth.jou \
#          -tclargs [LANES [STREAM_BYTES [SCORE_WORDS [ULTRA]]]] [synth.tcl options]
#
# Positional options, in order: HBM lanes (1 2 4 8 16 32, default 1), stream bytes
# (32 64 128, default 32), score words (4096 ... 32768, default 4096) and scratch in
# UltraRAM (1) or block RAM (0, default). Any
# remaining arguments (-out, -clock_ns, -flatten, -no_timing_driven) pass through
# to tools/f2/synth.tcl. Reports go to the current directory unless -out is given.
set root [file normalize [file join [file dirname [file normalize [info script]]] ../..]]
set positional {}
set passthrough {}
foreach arg $argv {
    if {[llength $passthrough] || [string match -* $arg]} {
        lappend passthrough $arg
    } else {
        lappend positional $arg
    }
}
if {[llength $positional] > 4} {error "expected lanes, stream bytes, score words and scratch ultra"}
set lanes [expr {[llength $positional] ? [lindex $positional 0] : 1}]
if {$lanes ni {1 2 4 8 16 32}} {error "invalid HBM lane count"}
set stream [expr {[llength $positional] > 1 ? [lindex $positional 1] : 32}]
set scores [expr {[llength $positional] > 2 ? [lindex $positional 2] : 4096}]
set ultra [expr {[llength $positional] > 3 ? [lindex $positional 3] : 0}]
if {$ultra ni {0 1}} {error "scratch ultra must be 0 or 1"}
if {$stream ni {32 64 128}} {error "invalid stream width"}
if {$scores ni {4096 8192 16384 32768}} {error "invalid score capacity"}
if {"-generic" in $passthrough} {error "qwen_ooc.tcl sets the generics itself"}

# Before handoff 36 the attention accumulator (76,800 bits at HEAD_DIM=128) was
# not a RAM pattern and Vivado stopped with Synth 8-3391 without this limit. It is
# now banked LUTRAM. Keep the limit until a Vivado run confirms the mapping.
set_param synth.elaboration.rodinMoreOptions {rt::set_parameter dissolveMemorySizeLimit 200000}

set argv $passthrough
foreach setting [list LANES=16 MATRIX_COLUMNS=8 LOCAL_WORDS=65536 HEAD_DIM=128 \
                      SCORE_WORDS=$scores SEQ_LAYERS=28 STREAM_BYTES=$stream STREAM_TOKENS=4 \
                      VECTOR_LANES=4 LEGACY_OPS=0 HBM_LANES=$lanes SCRATCH_ULTRA=$ultra] {
    lappend argv -generic $setting
}
puts "Qwen3 OOC settings $argv"
source [file join $root tools f2 synth.tcl]
report_timing -delay_type max -max_paths 30 -nworst 3 -file critical_paths.rpt

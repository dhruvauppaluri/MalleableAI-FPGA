# Run from a fresh Vivado output directory. Options in order: HBM lanes, stream bytes, score words.
set root [file normalize [file join [file dirname [info script]] ../..]]
if {[llength $argv] > 3} {error "expected lanes, stream bytes and score words"}
set lanes [expr {[llength $argv] ? [lindex $argv 0] : 1}]
if {$lanes ni {1 2 4 8 16 32}} {error "invalid HBM lane count"}
set stream [expr {[llength $argv] > 1 ? [lindex $argv 1] : 32}]
set scores [expr {[llength $argv] > 2 ? [lindex $argv 2] : 4096}]
if {$stream ni {32 64 128}} {error "invalid stream width"}
if {$scores ni {4096 8192 16384 32768}} {error "invalid score capacity"}
set argv {}
foreach setting [list LANES=16 MATRIX_COLUMNS=8 LOCAL_WORDS=65536 HEAD_DIM=128 \
                      SCORE_WORDS=$scores SEQ_LAYERS=28 STREAM_BYTES=$stream STREAM_TOKENS=4 \
                      VECTOR_LANES=4 LEGACY_OPS=0 HBM_LANES=$lanes] {
    lappend argv -generic $setting
}
puts "Qwen3 OOC settings $argv"
source [file join $root docs v2 evidence f2-ooc synth.tcl]
report_timing -delay_type max -max_paths 30 -nworst 3 -file critical_paths.rpt

# usage: vivado -mode batch -source paths.tcl -tclargs DCP OUT.tsv [N]
set dcp [lindex $argv 0]; set out [lindex $argv 1]
set n [expr {[llength $argv] > 2 ? [lindex $argv 2] : 3000}]
open_checkpoint $dcp
set f [open $out w]
puts $f "slack\tlevels\tstart\tend"
foreach p [get_timing_paths -max_paths $n -nworst 1 -unique_pins -sort_by slack -setup] {
    puts $f "[get_property SLACK $p]\t[get_property LOGIC_LEVELS $p]\t[get_property STARTPOINT_PIN $p]\t[get_property ENDPOINT_PIN $p]"
}
close $f

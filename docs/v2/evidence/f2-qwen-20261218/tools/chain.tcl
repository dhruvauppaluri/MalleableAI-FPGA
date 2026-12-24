# usage: chain.tcl DCP OUT N : cell chain of the N worst unique paths
set dcp [lindex $argv 0]; set out [lindex $argv 1]; set n [lindex $argv 2]
open_checkpoint $dcp
set f [open $out w]
puts $f "slack\tlevels\tstart\tend"
foreach p [get_timing_paths -max_paths 3000 -nworst 1 -unique_pins -sort_by slack -setup] {
    puts $f "[get_property SLACK $p]\t[get_property LOGIC_LEVELS $p]\t[get_property STARTPOINT_PIN $p]\t[get_property ENDPOINT_PIN $p]"
}
close $f
set g [open ${out}.chains w]
foreach p [get_timing_paths -max_paths $n -nworst 1 -sort_by group -setup -unique_pins] {
    puts $g "== [get_property SLACK $p] levels [get_property LOGIC_LEVELS $p]"
    foreach c [get_cells -of_objects $p] { puts $g "   $c [get_property REF_NAME $c]" }
}
close $g

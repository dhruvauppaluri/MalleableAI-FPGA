# usage: dump.tcl DCP OUT.tsv N : slack, levels, start, end and cell chain of N worst unique-pin paths
set dcp [lindex $argv 0]; set out [lindex $argv 1]; set n [lindex $argv 2]
open_checkpoint $dcp
set f [open $out w]
puts $f "slack\tlevels\tdatapath\tstart\tend\tcells"
foreach p [get_timing_paths -max_paths $n -nworst 1 -unique_pins -sort_by slack -setup] {
    set cells {}
    foreach c [get_cells -quiet -of_objects $p] { lappend cells "[get_property NAME $c]:[get_property REF_NAME $c]" }
    puts $f "[get_property SLACK $p]\t[get_property LOGIC_LEVELS $p]\t[get_property DATAPATH_DELAY $p]\t[get_property STARTPOINT_PIN $p]\t[get_property ENDPOINT_PIN $p]\t[join $cells { }]"
}
close $f

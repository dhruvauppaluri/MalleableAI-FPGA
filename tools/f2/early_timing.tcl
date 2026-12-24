# Early timing check of a linked, optimised design, before placement (about 15 minutes):
#   vivado -mode batch -nojournal -nolog -source tools/f2/early_timing.tcl -tclargs NAME.post_opt.dcp OUT
# Writes OUT.assess, OUT.complex, OUT.slack and OUT.suggest; tools/f2/early_timing.py OUT.slack sums up the paths.
open_checkpoint [lindex $argv 0]
set o [lindex $argv 1]
report_qor_assessment -file $o.assess
report_design_analysis -complexity -file $o.complex
set f [open $o.slack w]
foreach p [get_timing_paths -setup -max_paths 20000 -nworst 1 -slack_lesser_than 1.0] {
  puts $f "[get_property SLACK $p]\t[get_property LOGIC_LEVELS $p]\t[get_property DATAPATH_NET_DELAY $p]\t[get_property STARTPOINT_PIN $p]\t[get_property ENDPOINT_PIN $p]"
}
close $f
report_qor_suggestions -file $o.suggest

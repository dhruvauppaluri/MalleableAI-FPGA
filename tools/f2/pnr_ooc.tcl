# Out-of-context place and route of a synthesised v2_axi_top checkpoint.
#
#   vivado -mode batch -source tools/f2/pnr_ooc.tcl -log pnr.log -journal pnr.jou \
#          -tclargs SYNTH_DCP [-out DIR] [-clock_ns 5.0] [-io_ns 1.0] [-route 1] [-explore 0]
#
# Measures wire delay and SLR crossings before the F2 shell exists. The result is
# not a shipping build: there is no shell, HBM controller, floorplan or real clock
# source. -io_ns is the delay assumed outside every port in both directions. Port
# locations are unknown here, so register-to-register timing is reported apart and
# port hold checks are cut. -route 0 stops after placement, which is enough to rank paths.
# -explore 1 uses the timing-driven directives and runs phys_opt_design again after
# routing; it takes longer and gives a second sample of the same netlist.
#
# Written to DIR: timing_place.rpt, paths_place.tsv, slr.rpt, congestion.rpt and
# v2_axi_top_placed.dcp after placement; after routing timing_summary.rpt,
# timing_reg2reg.rpt, utilization.rpt, route_status.rpt, paths.tsv and
# v2_axi_top_routed.dcp. summary.txt has the slack after each step.
if {[llength $argv] < 1} {error "expected a synthesis checkpoint"}
set dcp [file normalize [lindex $argv 0]]
set out_dir [pwd]
set clock_ns 5.0
set io_ns 1.0
set route 1
set explore 0
foreach {name value} [lrange $argv 1 end] {
    switch -exact -- $name {
        -out { set out_dir [file normalize $value] }
        -clock_ns { set clock_ns $value }
        -io_ns { set io_ns $value }
        -route { set route $value }
        -explore { set explore $value }
        default { error "unknown option $name" }
    }
}
file mkdir $out_dir
cd $out_dir
set_param general.maxThreads 8
open_checkpoint $dcp

# The checkpoint carries the synthesis clock; replace it.
create_clock -name clk -period $clock_ns [get_ports clk]
set inputs [filter [all_inputs] {NAME != clk}]
set_input_delay -clock clk $io_ns $inputs
set_output_delay -clock clk $io_ns [all_outputs]
# The port delays do not include the clock insertion delay, so port hold checks fail
# by about 2 ns without meaning anything and would make the router add detours.
set_false_path -hold -from $inputs
set_false_path -hold -to [all_outputs]
# A clock source site gives out-of-context runs a clock delay and skew estimate.
set buffers [get_sites -quiet -filter {SITE_TYPE == BUFGCE}]
if {[llength $buffers]} {
    set_property HD.CLK_SRC [lindex $buffers [expr {[llength $buffers] / 2}]] [get_ports clk]
}

proc wns {args} {
    set p [get_timing_paths -setup -max_paths 1 {*}$args]
    return [expr {[llength $p] ? [get_property SLACK [lindex $p 0]] : "none"}]
}
proc stage {name} {
    global log
    set regs [all_registers]
    puts $log "$name wns [wns] reg2reg [wns -from $regs -to $regs] at [clock format [clock seconds] -gmt 1 -format %H:%M:%S]"
    flush $log
}
proc dump_paths {name} {
    set f [open $name w]
    puts $f "slack\tlevels\tdatapath\tstart\tend\tcells"
    foreach p [get_timing_paths -max_paths 40000 -nworst 1 -unique_pins -sort_by slack -setup] {
        puts $f "[get_property SLACK $p]\t[get_property LOGIC_LEVELS $p]\t[get_property DATAPATH_DELAY $p]\t[get_property STARTPOINT_PIN $p]\t[get_property ENDPOINT_PIN $p]\t"
    }
    close $f
}
set log [open summary.txt w]
puts $log "checkpoint $dcp\nclock_ns $clock_ns\nio_ns $io_ns\nvivado [version -short]"
stage synth
opt_design
stage opt
if {$explore} {place_design -directive ExtraTimingOpt} else {place_design}
stage place
report_utilization -slr -file slr.rpt
report_design_analysis -congestion -file congestion.rpt
report_timing_summary -file timing_place.rpt
write_checkpoint -force v2_axi_top_placed.dcp
dump_paths paths_place.tsv
if {!$route} {
    puts $log "done"
    close $log
    exit 0
}
if {$explore} {
    phys_opt_design -directive AggressiveExplore
    stage phys_opt
    route_design -directive AggressiveExplore
    stage route
    phys_opt_design -directive AggressiveExplore
    stage post_route_phys_opt
} else {
    phys_opt_design
    stage phys_opt
    route_design
    stage route
}

report_timing_summary -file timing_summary.rpt
report_timing -from [all_registers] -to [all_registers] -max_paths 20 -nworst 1 -file timing_reg2reg.rpt
report_utilization -file utilization.rpt
report_route_status -file route_status.rpt
write_checkpoint -force v2_axi_top_routed.dcp
dump_paths paths.tsv
puts $log "done"
close $log

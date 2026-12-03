# Run from the desired output directory. The script locates the checkout.
set script_dir [file dirname [file normalize [info script]]]
set repo [file normalize [file join $script_dir ../../../..]]
set part xcvu47p-fsvh2892-2-e

set makefile [open [file join $repo Makefile] r]
set make_text [read $makefile]
close $makefile
set make_text [string map [list "\\\n" " "] $make_text]
if {![regexp -line {^V2_AXI_RTL[ \t]*:=[ \t]*(.+)$} $make_text -> sources]} {
    error "Could not read V2_AXI_RTL from Makefile"
}

set_param general.maxThreads 8
foreach source $sources {
    read_verilog -sv [file join $repo $source]
}
read_xdc [file join $script_dir clock.xdc]
synth_design -top v2_axi_top -part $part -mode out_of_context {*}$argv
report_utilization -file utilization.rpt
report_utilization -hierarchical -file utilization_hierarchical.rpt
report_timing_summary -report_unconstrained -file timing_summary.rpt
write_checkpoint -force v2_axi_top_synth.dcp

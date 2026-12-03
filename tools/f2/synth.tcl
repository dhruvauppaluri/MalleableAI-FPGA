# Vivado out-of-context synthesis of v2_axi_top for the AWS F2 FPGA (VU47P).
#
#   vivado -mode batch -source tools/f2/synth.tcl -log synth.log -journal synth.jou \
#          -tclargs [-out DIR] [-generic NAME=VALUE]... [-clock_ns 4.0] \
#                   [-flatten rebuilt|none|full] [-no_timing_driven]
#
# Defaults reproduce the decoder-sized product build: 12,288 scratch words and
# 8-element heads (Stories260K shape). Pass -generic to override or add any
# v2_axi_top parameter, for example -generic VECTOR_LANES=8.
# -flatten none keeps the hierarchy so per-module utilization is exact.
#
# Reports written to DIR (default: current directory): utilization.rpt,
# utilization_hierarchical.rpt, ram_utilization.rpt, timing_summary.rpt,
# timing_top10.rpt, v2_axi_top_synth.dcp. synth.log (from -log) holds the full
# Vivado log, including every RAM and DSP mapping message.

set script_dir [file dirname [file normalize [info script]]]
set repo [file normalize [file join $script_dir ../..]]
set part xcvu47p-fsvh2892-2-e

set out_dir [pwd]
set clock_ns 4.0
set flatten rebuilt
set timing_driven 1
set generics {}
set user_generics 0

set i 0
set n [llength $argv]
while {$i < $n} {
    set arg [lindex $argv $i]
    switch -exact -- $arg {
        -out { incr i; set out_dir [file normalize [lindex $argv $i]] }
        -clock_ns { incr i; set clock_ns [lindex $argv $i] }
        -flatten { incr i; set flatten [lindex $argv $i] }
        -no_timing_driven { set timing_driven 0 }
        -generic { incr i; lappend generics [lindex $argv $i]; set user_generics 1 }
        default { error "unknown option $arg" }
    }
    incr i
}
if {$flatten ni {rebuilt none full}} {
    error "-flatten must be rebuilt, none or full"
}
if {!$user_generics} {
    set generics {LOCAL_WORDS=12288 HEAD_DIM=8}
}

file mkdir $out_dir
cd $out_dir

# Source list: the Makefile's V2_AXI_RTL, so RTL changes cannot drift from the tests.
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

set xdc [open [file join $out_dir clock.xdc] w]
puts $xdc "create_clock -name clk -period $clock_ns \[get_ports clk\]"
close $xdc
read_xdc [file join $out_dir clock.xdc]

set cmd [list synth_design -top v2_axi_top -part $part -mode out_of_context \
             -flatten_hierarchy $flatten]
foreach g $generics {
    lappend cmd -generic $g
}
if {!$timing_driven} {
    lappend cmd -no_timing_driven
}
puts "synth_design command: $cmd"
{*}$cmd

report_utilization -file utilization.rpt
report_utilization -hierarchical -file utilization_hierarchical.rpt
catch {report_ram_utilization -file ram_utilization.rpt}
report_timing_summary -report_unconstrained -file timing_summary.rpt
catch {report_timing -max_paths 10 -nworst 1 -sort_by slack -file timing_top10.rpt}
write_checkpoint -force v2_axi_top_synth.dcp

# Record exactly what was run.
set manifest [open [file join $out_dir run.txt] w]
puts $manifest "part $part"
puts $manifest "clock_ns $clock_ns"
puts $manifest "flatten $flatten"
puts $manifest "timing_driven $timing_driven"
puts $manifest "generics $generics"
puts $manifest "sources $sources"
puts $manifest "vivado [version -short]"
close $manifest

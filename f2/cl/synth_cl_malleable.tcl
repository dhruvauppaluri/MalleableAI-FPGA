# Synthesis of cl_malleable for the AWS F2 HDK flow. setup_cl.sh copies it to
# $CL_DIR/build/scripts; AWS's build_all.tcl sources it with its variables set.
source ${HDK_SHELL_DIR}/build/scripts/synth_cl_header.tcl

print "Reading user source codes"
read_verilog -sv [glob ${src_post_enc_dir}/*.{s,}v]
set_property include_dirs [list ${src_post_enc_dir} ${HDK_SHELL_DESIGN_DIR}/interfaces] [current_fileset]

print "Reading CL IP blocks"
read_ip ${HDK_IP_SRC_DIR}/cl_hbm/cl_hbm.xci

print "Reading user constraints"
read_xdc [list ${constraints_dir}/cl_synth_user.xdc ${constraints_dir}/cl_timing_user.xdc]
set_property PROCESSING_ORDER LATE [get_files cl_synth_user.xdc]
set_property PROCESSING_ORDER LATE [get_files cl_timing_user.xdc]

print "Starting synthesizing customer design ${CL}"
update_compile_order -fileset sources_1
synth_design -mode out_of_context -top ${CL} -verilog_define XSDB_SLV_DIS -part ${DEVICE_TYPE} -keep_equivalent_registers

report_utilization -hierarchical -hierarchical_depth 4 -file ${reports_dir}/${CL}.${TAG}.post_synth_utilization.rpt
report_timing_summary -max_paths 20 -file ${reports_dir}/${CL}.${TAG}.post_synth_timing.rpt

source ${HDK_SHELL_DIR}/build/scripts/synth_cl_footer.tcl

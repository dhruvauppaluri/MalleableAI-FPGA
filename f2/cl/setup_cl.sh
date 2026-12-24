#!/usr/bin/env bash
# Assemble an AWS HDK build directory for cl_malleable.
#   usage: setup_cl.sh DEST/cl_malleable      (DEST/cl_malleable must not exist)
# Needs AWS_FPGA_REPO_DIR set by the HDK's hdk_setup.sh. It copies this
# repository's sources and links AWS's build scripts; it changes nothing in the
# HDK, starts no tool and calls no AWS service. Then, with CL_DIR=DEST/cl_malleable:
#   cd $CL_DIR/build/scripts && ./aws_build_dcp_from_cl.py -c cl_malleable
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
: "${AWS_FPGA_REPO_DIR:?source hdk_setup.sh first}"
cl=${1:?usage: setup_cl.sh DEST/cl_malleable}
[ "$(basename "$cl")" = cl_malleable ] || { echo "the directory must be named cl_malleable" >&2; exit 2; }
[ ! -e "$cl" ] || { echo "$cl exists" >&2; exit 2; }
aws=$AWS_FPGA_REPO_DIR/hdk/common/shell_stable/build/scripts
template=$AWS_FPGA_REPO_DIR/hdk/cl/examples/CL_TEMPLATE
[ -d "$aws" ] && [ -d "$template" ] || { echo "no F2 HDK at $AWS_FPGA_REPO_DIR" >&2; exit 2; }

mkdir -p "$cl/design" "$cl/build/scripts" "$cl/build/constraints"
for f in $(make -s -C "$repo" print-f2-rtl); do cp "$repo/$f" "$cl/design/"; done
cp "$repo/rtl/f2/f2_address_map.svh" "$repo/f2/cl/cl_malleable.sv" "$repo/f2/cl/cl_malleable_hbm.sv" "$cl/design/"
cp "$template/design/cl_id_defines.vh" "$cl/design/"
for f in aws_build_dcp_from_cl.py build_all.tcl encrypt.tcl; do ln -s "$aws/$f" "$cl/build/scripts/$f"; done
# AWS clears DONT_TOUCH on the HBM core at its own examples' path; use ours.
theirs='CL_HBM/HBM_PRESENT_EQ_1.HBM_WRAPPER_I/HBM_CORE_I/inst'
grep -qF "$theirs" "$aws/build_level_1_cl.tcl" || { echo "AWS build_level_1_cl.tcl changed: check the HBM DONT_TOUCH step" >&2; exit 2; }
sed "s#$theirs#CL_HBM/HBM_CORE_I/inst#g" "$aws/build_level_1_cl.tcl" > "$cl/build/scripts/build_level_1_cl.tcl"
cp "$repo/f2/cl/synth_cl_malleable.tcl" "$cl/build/scripts/"
cp "$repo"/f2/cl/*.xdc "$cl/build/constraints/"
echo "created $cl"

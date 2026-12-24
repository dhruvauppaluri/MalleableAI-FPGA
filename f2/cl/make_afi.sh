#!/usr/bin/env bash
# Package a routed build that meets timing and create its FPGA image.
#   make_afi.sh CL_DIR BUILD_TAG BUCKET NAME [--package-only]
# Needs hdk_setup.sh sourced, Vivado on PATH and AWS permission for the bucket
# (docs/v2/F2_IMAGE_STEPS.md). Creating the image needs the owner's approval.
set -euo pipefail
export CL_DIR=$(realpath "$1") AWS_PAGER=
tag=$2 bucket=$3 name=$4 only=${5:-}
cl=$(basename "$CL_DIR") checkpoints=$CL_DIR/build/checkpoints
dcp=$checkpoints/$cl.$tag.post_route.dcp
[ ! -e "$checkpoints/$cl.$tag.post_route.VIOLATED.dcp" ] && [ -f "$dcp" ] || {
    echo "ERROR: $tag has no routed checkpoint that meets timing" >&2; exit 1; }
# AWS names a build by its date, and the manifest carries it.
stamp=$(date -u -r "$dcp" +%Y_%m_%d-%H%M%S)
ln -sf "$dcp" "$checkpoints/$cl.$stamp.post_route.dcp"
ln -sf "$checkpoints/$tag.debug_probes.ltx" "$checkpoints/$stamp.debug_probes.ltx"
cd "$CL_DIR/build/scripts"
python3 aws_build_dcp_from_cl.py -c "$cl" -m small_shell --package-only -t "$stamp" --no-encrypt \
    --clock_recipe_a A1 --clock_recipe_b B2 --clock_recipe_c C0 --clock_recipe_hbm H2
tar=$checkpoints/$stamp.Developer_CL.tar
tar -tvf "$tar"
tar -xOf "$tar" "./to_aws/$stamp.manifest.txt"
[ "$only" = --package-only ] && exit 0
aws s3 cp --no-progress "$tar" "s3://$bucket/dcp/$stamp.Developer_CL.tar"
aws ec2 create-fpga-image --name "$name" --description "MalleableAI-FPGA V2, build $stamp" \
    --input-storage-location "Bucket=$bucket,Key=dcp/$stamp.Developer_CL.tar" \
    --logs-storage-location "Bucket=$bucket,Key=logs/"

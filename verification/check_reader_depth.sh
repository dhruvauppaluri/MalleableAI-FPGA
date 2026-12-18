#!/bin/sh
# Keep the slow safety proof separate from routine reachability checks.
set -eu
case "$1" in
  witness) safety="" ;;
  safety) safety="sat -seq 14 -set-at 1 reset 1 -set-assumes -prove-asserts -verify" ;;
  *) echo "expected witness or safety" >&2; exit 2 ;;
esac
for mode in 0 1; do
  log="$2/reader-$1-$mode.log"
  "${YOSYS:-yosys}" -q -l "$log" -p "read_verilog -formal -D SYNTHESIS -sv rtl/memory/hbm_striped_reader.sv;
    chparam -set ADDR_BITS 16 -set LANES 2 -set DATA_BYTES 4 -set STRIPE_BYTES 8 -set MAX_BURST 2 \
    -set OUTSTANDING 4 -set LOCAL_ADDRESSING $mode -set ORDER_DEPTH 8 -set LANE_FIFO 8 hbm_striped_reader;
    prep -top hbm_striped_reader; memory_map; opt; async2sync; chformal -lower;
    sat -seq 15 -set-at 1 reset 1 -set-assumes -set-at 12 proof[0].queued 4 -set-at 12 proof[1].queued 4 -set-at 15 pop 1 -show proof[0].queued -show proof[1].queued -show pop;
    $safety"
  grep -q 'SAT solving finished - model found' "$log"
  echo "PASS reader $1 LOCAL_ADDRESSING=$mode"
done

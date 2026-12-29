#!/bin/bash
# Today's guessers against new ones with a word list that follows the user, on the F2 card, for the texts of a folder.
#   users_card.sh WORK CARD CHECKPOINT SHIFTS BASIS [PYTHON]
# WORK holds today.npz, new.npz, rows.npz (guesser_export) and, for each text, NAME.npz (text_run reference); a text with NAME-words.json
# also gets that list. Results go to WORK/out, programs (1.2 GB each) to /dev/shm for as long as they are needed.
# Finished results are kept, so the script can be started again. Every token of every run must equal the reference.
set -u
work=$1 card=$2 checkpoint=$3 shifts=$4 basis=$5 python=${6:-python3}
runs=/dev/shm/users-card; mkdir -p "$runs" "$work/out"
export PYTHONPATH=. OMP_NUM_THREADS=4
prepare() { "$python" -m tools.f2.live_run prepare "$1" "$2" "$3" --checkpoint "$checkpoint" --shifts "$shifts" --head-basis "$basis" --spans --three "${@:4}" > "$3.log" 2>&1; }
measure() { sudo -n env PYTHONPATH=. "$python" -m tools.f2.live_run run "$1" "$2" --card "$card" --repeat 3 2>&1 | tail -n 1 | cut -c1-300 | tee -a "$work/out/results"; }
for reference in "$work"/refs/*.npz; do
  name=$(basename "$reference" .npz); words="$work/refs/$name-words.json"
  [ -e "$work/out/$name-new.json" ] && [ -e "$work/out/$name-today.json" ] && continue
  extra=(); [ -e "$words" ] && extra=(--words "$words" --rows "$work/rows.npz")
  prepare "$reference" "$work/today.npz" "$runs/today.run" &
  prepare "$reference" "$work/new.npz" "$runs/new.run" ${extra[@]+"${extra[@]}"} &
  wait
  for arm in today new; do
    if [ -e "$runs/$arm.run" ]; then measure "$runs/$arm.run" "$work/out/$name-$arm.json"; else echo "$name $arm not prepared: $(tail -n 1 "$runs/$arm.run.log")" | tee -a "$work/out/results"; fi
  done
  # The cost of changing the list, once, on the first program of the new guessers.
  if [ -e "$words" ] && [ ! -e "$work/out/list-cost.json" ] && [ -e "$runs/new.run" ]; then
    sudo -n env PYTHONPATH=. "$python" -m tools.f2.list_cost "$work/out/list-cost.json" "$runs/new.run" "$work/rows.npz" "$work"/refs/user0[1-6]-words.json --checkpoint "$checkpoint" --card "$card" | tee -a "$work/out/results"
  fi
  rm -f "$runs"/*.run
done

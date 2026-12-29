#!/bin/bash
# Today's guessers against new ones with a word list that follows the user, on the F2 card, for the texts of a folder.
#   users_card.sh WORK CARD CHECKPOINT SHIFTS BASIS [PYTHON] [NAME...]
# WORK holds today.npz, new.npz, rows.npz (guesser_export) and, for each text, NAME.npz (text_run reference); a text with NAME-words.json
# also gets that list. Results go to WORK/out, programs (1.2 GB each) to WORK/runs for as long as they are needed: WORK belongs on a tmpfs of its own
# (systemd empties /dev/shm when the user logs out).
# Texts go in batches: BATCH texts are prepared, JOBS programs at a time, and measured only then, on a quiet host.
# Finished results are kept, so the script can be started again. Every token of every run must equal the reference.
set -u
export work=$1 checkpoint=$3 shifts=$4 basis=$5 python=${6:-python3} PYTHONPATH=. OMP_NUM_THREADS=3; card=$2
shift $(($# < 6 ? $# : 6))
export runs=$work/runs; mkdir -p "$runs" "$work/out"
[ $# -gt 0 ] || set -- $(cd "$work/refs" && ls *.npz | sed 's/\.npz$//')
prepare() {                                        # NAME ARM
  [ -e "$work/out/$1-$2.json" ] && return
  extra=(); words=$work/refs/$1-words.json
  [ "$2" = new ] && [ -e "$words" ] && extra=(--words "$words" --rows "$work/rows.npz")
  "$python" -m tools.f2.live_run prepare "$work/refs/$1.npz" "$work/$2.npz" "$runs/$1-$2.run" --checkpoint "$checkpoint" --shifts "$shifts" --head-basis "$basis" \
    --spans --three ${extra[@]+"${extra[@]}"} > "$runs/$1-$2.log" 2>&1 || echo "$1 $2 not prepared: $(tail -n 1 "$runs/$1-$2.log")" >> "$work/out/results"
}
export -f prepare
while [ $# -gt 0 ]; do
  batch=("${@:1:${BATCH:-24}}"); shift ${#batch[@]}
  for name in "${batch[@]}"; do echo "$name today"; echo "$name new"; done | xargs -P "${JOBS:-13}" -n 2 bash -c 'prepare "$0" "$1"'
  echo "prepared ${#batch[@]} at $(date +%T)" >> "$work/out/progress"
  for name in "${batch[@]}"; do
    for arm in today new; do
      program=$runs/$name-$arm.run; [ -e "$program" ] || continue
      sudo -n env PYTHONPATH=. "$python" -m tools.f2.live_run run "$program" "$work/out/$name-$arm.json" --card "$card" --repeat 3 2>&1 | tail -n 1 | cut -c1-300 | sed "s/^/$arm /" >> "$work/out/results"
      # The cost of changing the list, once, on a program of the new guessers.
      if [ $arm = new ] && [ -e "$work/refs/$name-words.json" ] && [ ! -e "$work/out/list-cost.json" ]; then
        sudo -n env PYTHONPATH=. "$python" -m tools.f2.list_cost "$work/out/list-cost.json" "$program" "$work/rows.npz" "$work"/refs/user0[1-6]-words.json --checkpoint "$checkpoint" --card "$card" > "$work/out/list-cost.txt" 2>&1
      fi
      rm -f "$program"
    done
  done
  echo "measured ${#batch[@]} at $(date +%T)" >> "$work/out/progress"
done
touch "$work/out/DONE"

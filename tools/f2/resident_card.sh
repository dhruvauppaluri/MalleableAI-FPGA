#!/bin/bash
# A program that stays on the F2 card (ADR-0028): the 72 requests of the sessions, scripted chats, then the errors.
#   resident_card.sh WORK CARD CHECKPOINT SHIFTS BASIS [PYTHON]
# WORK holds new.npz, rows.npz, step-rule.json, day-answers.json and talks.json. Results go to WORK/out. The rules are in docs/v2/workload-guessers/MANIFEST.md.
set -eu
work=$1 card=$2 checkpoint=$3 shifts=$4 basis=$5 python=${6:-python3}
export PYTHONPATH=.
mkdir -p "$work/out"
[ -e "$work/resident.run" ] || "$python" -m tools.f2.resident_run prepare "$work/new.npz" "$work/resident.run" --checkpoint "$checkpoint" --shifts "$shifts" --head-basis "$basis"
run() { sudo -n env PYTHONPATH=. "$python" -m tools.f2.resident_run "$@" --card "$card" --checkpoint "$checkpoint" --rows "$work/rows.npz" --rule "$work/step-rule.json" 2>&1 | tail -n 4 | tee -a "$work/out/results"; }
run day "$work/resident.run" "$work/out/day.json" --answers "$work/day-answers.json"
run talks "$work/resident.run" "$work/out/talks.json" --talks "$work/talks.json"
touch "$work/out/DONE"

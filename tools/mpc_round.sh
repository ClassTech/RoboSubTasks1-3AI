#!/bin/bash
# Fine-tunes the tasks skills on the MPC with preview on (2026-12), at three action-change penalties, from the 7.5 kg
# bests with their settings, then trains each new policy's done detector. Scoring the combinations comes after.
#   tools/mpc_round.sh > logs/mpc_round.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc MPC_PREVIEW=1
PY=.venv/bin/python
COMMON="--detector noisy --envs 9 --eval-episodes 100 --learning-rate 1e-4 --randomize --center-line-weight 0.5"
PENALTIES="0 0.003 0.01"
tag() { case $1 in 0) echo p0;; 0.003) echo p3;; 0.01) echo p10;; esac; }

train_skill() {   # skill task steps resume extra-args...
    local skill=$1 task=$2 steps=$3 resume=$4; shift 4
    for p in $PENALTIES; do
        name=${skill}_mpc_$(tag $p)
        $PY train.py --name $name --task $task $COMMON --steps $steps --resume $resume \
            --seed 40 --action-change-penalty $p "$@" > logs/train_$name.log 2>&1 &
    done
    wait
}
echo "$(date) gate"
train_skill tgate tasks_gate 1.5e6 runs/tgate6_75kg_s28/best_model.zip --gate-handoffs 0.5
echo "$(date) turnaround"
train_skill tturn tasks_turnaround 6e5 runs/tturn10_75kg_s33/best_model.zip --scramble-starts 0.3
echo "$(date) slalom"
train_skill tslalom tasks_slalom 2e6 runs/tslalom19_75kg_s31/best_model.zip --back-lead-ins 1.0 --gate-lead-ins 1.0

echo "$(date) done detectors"
for p in $PENALTIES; do
    t=$(tag $p)
    $PY tools/train_done_detector.py --task tasks_gate --policy runs/tgate_mpc_$t/best_model.zip --mission-starts 0.5 \
        --threshold 0.7 --confirm 3 --workers 10 > logs/done_tgate_mpc_$t.log 2>&1
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/tslalom_mpc_$t/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_tslalom_mpc_$t.log 2>&1
    $PY tools/train_done_detector.py --task tasks_turnaround --policy runs/tturn_mpc_$t/best_model.zip \
        --threshold 0.5 --confirm 3 --workers 10 > logs/done_tturn_mpc_$t.log 2>&1
done
echo "$(date) finished"

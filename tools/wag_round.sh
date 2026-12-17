#!/bin/bash
# Fine-tunes the tasks skills on the MPC (preview off) against pilot-induced oscillation: a yaw-wag cost of 1e-4 (seed 41)
# or 3e-4 (seed 42) per squared change in yaw rate, with the action means held inside +-1 (2026-12), from the bound round's
# s42 final models with their settings, then trains each new policy's done detector. Scoring the combinations comes after.
#   tools/wag_round.sh > logs/wag_round.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc
PY=.venv/bin/python
COMMON="--detector noisy --envs 9 --eval-episodes 100 --learning-rate 1e-4 --randomize --center-line-weight 0.5"
SEEDS="41 42"
wag() { [ $1 = 41 ] && echo 1e-4 || echo 3e-4; }

train_skill() {   # skill task steps resume extra-args...
    local skill=$1 task=$2 steps=$3 resume=$4; shift 4
    for sd in $SEEDS; do
        name=${skill}_wag_s$sd
        $PY train.py --name $name --task $task $COMMON --steps $steps --resume $resume \
            --seed $sd --action-bound-penalty 1.0 --yaw-wag-penalty $(wag $sd) "$@" > logs/train_$name.log 2>&1 &
    done
}
echo "$(date) gate and turnaround"
train_skill tgate tasks_gate 1.5e6 runs/tgate_bound_s42/final_model.zip --gate-handoffs 0.5
train_skill tturn tasks_turnaround 6e5 runs/tturn_bound_s42/final_model.zip --scramble-starts 0.3
wait
echo "$(date) slalom"
train_skill tslalom tasks_slalom 2e6 runs/tslalom_bound_s42/final_model.zip --back-lead-ins 1.0 --gate-lead-ins 1.0
wait

echo "$(date) done detectors"
for sd in $SEEDS; do
    t=s$sd
    $PY tools/train_done_detector.py --task tasks_gate --policy runs/tgate_wag_$t/best_model.zip --mission-starts 0.5 \
        --threshold 0.7 --confirm 3 --workers 10 > logs/done_tgate_wag_$t.log 2>&1
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/tslalom_wag_$t/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_tslalom_wag_$t.log 2>&1
    $PY tools/train_done_detector.py --task tasks_turnaround --policy runs/tturn_wag_$t/best_model.zip \
        --threshold 0.5 --confirm 3 --workers 10 > logs/done_tturn_wag_$t.log 2>&1
done
echo "$(date) finished"

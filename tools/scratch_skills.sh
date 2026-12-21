#!/bin/bash
# Trains the slalom and turnaround from scratch on the MPC (2026-12), as tools/scratch_gate.sh did the gate: action means
# held inside +-1 and the yaw-wag cost from the start, the starts the 7.5 kg skills finished on (the slalom flown in from the
# gate and the turnaround, the turnaround with scrambled memories), lr 3e-4. The slalom gets 6M steps (it was never trained
# from scratch on these starts; its from-scratch try reached 37-57% in 4M). Then done detectors and missions with the
# chosen new gate, on 300 starts.
#   tools/scratch_skills.sh <yaw-wag cost> <gate .zip> > logs/scratch_skills.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
WAG=$1; GATE=$2
SEEDS="61 62"
COMMON="--detector noisy --envs 9 --eval-episodes 100 --learning-rate 3e-4 --randomize --center-line-weight 0.5 \
        --action-bound-penalty 1.0 --yaw-wag-penalty $WAG"

echo "$(date) slalom and turnaround from scratch, wag $WAG, gate $GATE"
for sd in $SEEDS; do
    $PY train.py --name tslalom_scratch_s$sd --task tasks_slalom $COMMON --steps 6e6 --seed $sd \
        --back-lead-ins 1.0 --gate-lead-ins 1.0 > logs/train_tslalom_scratch_s$sd.log 2>&1 &
    $PY train.py --name tturn_scratch_s$sd --task tasks_turnaround $COMMON --steps 2e6 --seed $sd \
        --scramble-starts 0.3 > logs/train_tturn_scratch_s$sd.log 2>&1 &
done
wait

echo "$(date) done detectors"
for sd in $SEEDS; do
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/tslalom_scratch_s$sd/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_tslalom_scratch_s$sd.log 2>&1
    $PY tools/train_done_detector.py --task tasks_turnaround --policy runs/tturn_scratch_s$sd/best_model.zip \
        --threshold 0.5 --confirm 3 --workers 10 > logs/done_tturn_scratch_s$sd.log 2>&1
done

echo "$(date) missions (all three new skills)"
for sd in $SEEDS; do
    echo "== slalom s$sd, turnaround s$sd"
    $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance --gate $GATE \
        --slalom runs/tslalom_scratch_s$sd/best_model.zip --turnaround runs/tturn_scratch_s$sd/best_model.zip \
        > logs/mission_scratch_all_s$sd.log 2>&1
    grep -vE "^\s+1[0-9]{4}:" logs/mission_scratch_all_s$sd.log | tail -3
done
echo "$(date) finished"

#!/bin/bash
# Fine-tunes the from-scratch MPC slalom (tslalom_scratch_s62 best: 89% on its test starts, but ~47 s against the 7.5 kg
# slalom's ~34 s, and swinging 43-89% at lr 3e-4) at lr 1e-4, as the 7.5 kg slalom was fine-tuned, 2M steps, with the same
# bound and weave costs and starts (2026-12). Then done detectors and missions with the new gate and turnaround.
#   tools/slalom_ft.sh > logs/slalom_ft.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
GATE=runs/tgate_scratch_s53/best_model.zip; TURN=runs/tturn_scratch_s62/best_model.zip
SEEDS="63 64"

echo "$(date) slalom fine-tune"
for sd in $SEEDS; do
    $PY train.py --name tslalom_ft_s$sd --task tasks_slalom --detector noisy --envs 9 --eval-episodes 100 \
        --learning-rate 1e-4 --randomize --center-line-weight 0.5 --action-bound-penalty 1.0 --yaw-wag-penalty 3e-5 \
        --steps 2e6 --seed $sd --resume runs/tslalom_scratch_s62/best_model.zip \
        --back-lead-ins 1.0 --gate-lead-ins 1.0 > logs/train_tslalom_ft_s$sd.log 2>&1 &
done
wait

echo "$(date) done detectors"
for sd in $SEEDS; do
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/tslalom_ft_s$sd/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_tslalom_ft_s$sd.log 2>&1
done

echo "$(date) missions"
for sd in $SEEDS; do
    echo "== slalom ft s$sd"
    $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance --gate $GATE \
        --slalom runs/tslalom_ft_s$sd/best_model.zip --turnaround $TURN > logs/mission_slalom_ft_s$sd.log 2>&1
    grep -vE "^\s+1[0-9]{4}:" logs/mission_slalom_ft_s$sd.log | tail -3
done
echo "$(date) finished"

#!/bin/bash
# Trains the slalom from scratch on the MPC with rate-command turning (TURN_MODE=rate: the turn action moves a held
# heading target, zero holds it; 2026-12), as the gate was (tools/scratch_gate.sh with TURN_MODE=rate). Action means held
# inside +-1, no weave cost, the 7.5 kg slalom's starts (flown in by the earlier skills, which keep their own turning),
# 6M steps at lr 3e-4. Then done detectors and missions with the given rate-mode gate and the from-scratch turnaround.
#   tools/rate_slalom.sh <gate .zip> > logs/rate_slalom.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1 TURN_MODE=rate
PY=.venv/bin/python
GATE=$1; TURN=runs/tturn_scratch_s62/best_model.zip
SEEDS="91 92"

echo "$(date) rate-mode slalom from scratch, gate $GATE"
for sd in $SEEDS; do
    $PY train.py --name tslalom_rate_s$sd --task tasks_slalom --detector noisy --envs 9 --eval-episodes 100 \
        --learning-rate 3e-4 --randomize --center-line-weight 0.5 --action-bound-penalty 1.0 \
        --steps 6e6 --seed $sd --back-lead-ins 1.0 --gate-lead-ins 1.0 > logs/train_tslalom_rate_s$sd.log 2>&1 &
done
wait

echo "$(date) done detectors"
for sd in $SEEDS; do
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/tslalom_rate_s$sd/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_tslalom_rate_s$sd.log 2>&1
done

echo "$(date) missions"
for sd in $SEEDS; do
    for m in best final; do
        echo "== slalom rate s$sd $m"
        $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance --gate $GATE \
            --slalom runs/tslalom_rate_s$sd/${m}_model.zip --turnaround $TURN > logs/mission_slalom_rate_s${sd}_$m.log 2>&1
        grep -vE "^\s+1[0-9]{4}:" logs/mission_slalom_rate_s${sd}_$m.log | head -2
    done
done
echo "$(date) finished"

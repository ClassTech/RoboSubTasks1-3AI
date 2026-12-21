#!/bin/bash
# Fine-tunes the bound round's slalom (tslalom_bound_s42 best: reliable and quick on the MPC, but weaving) with the reversal
# cost (sub_env.ReversalCost: only swings that reverse within 1 s pay, so the quick turn-and-settle corrections the narrow
# lanes need are free), 1e-4 (seed 71) or 3e-4 (seed 72), action means held inside +-1, the slalom's own starts, lr 1e-4,
# 2M steps (2026-12). The all-change weave cost had slowed every slalom ~40%. Then done detectors and missions with the
# new gate and turnaround.
#   tools/reversal_slalom.sh > logs/reversal_slalom.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
GATE=runs/tgate_scratch_s53/best_model.zip; TURN=runs/tturn_scratch_s62/best_model.zip
rev() { [ $1 = 71 ] && echo 1e-4 || echo 3e-4; }
SEEDS="71 72"

echo "$(date) slalom with the reversal cost"
for sd in $SEEDS; do
    $PY train.py --name tslalom_rev_s$sd --task tasks_slalom --detector noisy --envs 9 --eval-episodes 100 \
        --learning-rate 1e-4 --randomize --center-line-weight 0.5 --action-bound-penalty 1.0 --yaw-reversal-penalty $(rev $sd) \
        --steps 2e6 --seed $sd --resume runs/tslalom_bound_s42/best_model.zip \
        --back-lead-ins 1.0 --gate-lead-ins 1.0 > logs/train_tslalom_rev_s$sd.log 2>&1 &
done
wait

echo "$(date) done detectors"
for sd in $SEEDS; do
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/tslalom_rev_s$sd/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_tslalom_rev_s$sd.log 2>&1
done

echo "$(date) missions"
for sd in $SEEDS; do
    for m in best final; do
        echo "== slalom rev s$sd $m"
        $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance --gate $GATE \
            --slalom runs/tslalom_rev_s$sd/${m}_model.zip --turnaround $TURN > logs/mission_slalom_rev_s${sd}_$m.log 2>&1
        grep -vE "^\s+1[0-9]{4}:" logs/mission_slalom_rev_s${sd}_$m.log | head -2
    done
done
echo "$(date) finished"

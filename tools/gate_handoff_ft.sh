#!/bin/bash
# Fine-tunes the rate-command gate (tgate_scratch_s81) to hand over straight: a cost after the pass on drifting off
# the passage's center line and turning off straight through (--gate-handoff-weight). Most of the rate slalom's
# collisions followed gate handoffs off-center and turned toward the outer pole (2026-12).
#   tools/gate_handoff_ft.sh 83:3 84:6 > logs/gate_handoff_ft.log 2>&1      (seed:weight)
# Then each policy's done detector, then missions on 300 starts with the handoff-tuned slalom and the rate turnaround.
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1 TURN_MODE=rate MPC_YAW_PRIORITY=${MPC_YAW_PRIORITY:-1}
PY=.venv/bin/python
FROM=runs/tgate_scratch_s81/best_model.zip
OTHERS="--slalom runs/tslalom_hand_s95/best_model.zip --turnaround runs/tturn_scratch_s62/best_model.zip"

echo "$(date) gate handoff fine-tune from $FROM: $* (MPC_YAW_PRIORITY=$MPC_YAW_PRIORITY)"
for pair in "$@"; do
    sd=${pair%%:*}; w=${pair#*:}
    $PY train.py --name tgate_hand_s$sd --task tasks_gate --detector noisy --envs 9 --eval-episodes 100 \
        --steps 2e6 --learning-rate 1e-4 --resume $FROM --randomize --center-line-weight 0.5 --gate-handoffs 0.5 \
        --action-bound-penalty 1.0 --gate-handoff-weight $w --seed $sd > logs/train_tgate_hand_s$sd.log 2>&1 &
done
wait

echo "$(date) done detectors"
for pair in "$@"; do
    sd=${pair%%:*}
    $PY tools/train_done_detector.py --task tasks_gate --policy runs/tgate_hand_s$sd/best_model.zip --mission-starts 0.5 \
        --threshold 0.7 --confirm 3 --workers 10 > logs/done_tgate_hand_s$sd.log 2>&1   # Beside both models
done

echo "$(date) missions"
for pair in "$@"; do
    sd=${pair%%:*}
    for m in best final; do
        echo "== tgate_hand_s$sd $m"
        $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance $OTHERS \
            --gate runs/tgate_hand_s$sd/${m}_model.zip > logs/mission_tgate_hand_s${sd}_$m.log 2>&1
        grep -vE "^\s+1[0-9]{4}:" logs/mission_tgate_hand_s${sd}_$m.log | tail -3
    done
done
echo "$(date) finished"

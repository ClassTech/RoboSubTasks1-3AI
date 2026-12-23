#!/bin/bash
# Fine-tunes the rate-mode slalom (tslalom_rate_ft_s93 best) on the handoffs it gets in the mission: its lead-ins
# are flown by the new gate (tgate_scratch_s81) and turnaround (tturn_scratch_s62), and the slalom out before the
# turnaround by itself, each in its own turn mode; 30% of those starts are also pushed toward the lane's outer pole.
# It hit set 1's outer pole after the new gate's right-lane handoffs (19 of 24 collisions in 300 missions), having
# trained on an older gate's. Two seeds, 3M steps, lr 1e-4 falling to 0. Then done detectors and missions.
#   tools/slalom_handoff_ft.sh > logs/slalom_handoff_ft.log 2>&1
# Settings can be given in the environment: FROM (start), SEEDS, NAME (run prefix), STEPS, SLALOM_LEAD_GATE,
# SLALOM_LEAD_TURNAROUND, SLALOM_LEAD_SLALOM. The defaults are the first round's.
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1 TURN_MODE=rate
export SLALOM_LEAD_GATE=${SLALOM_LEAD_GATE:-runs/tgate_scratch_s81/best_model.zip}
export SLALOM_LEAD_TURNAROUND=${SLALOM_LEAD_TURNAROUND:-runs/tturn_scratch_s62/best_model.zip}
export SLALOM_LEAD_SLALOM=${SLALOM_LEAD_SLALOM:-runs/tslalom_rate_ft_s93/best_model.zip}
PY=.venv/bin/python
GATE=$SLALOM_LEAD_GATE; TURN=$SLALOM_LEAD_TURNAROUND
FROM=${FROM:-runs/tslalom_rate_ft_s93/best_model.zip}
SEEDS=${SEEDS:-"95 96"}
NAME=${NAME:-tslalom_hand}
STEPS=${STEPS:-3e6}

echo "$(date) slalom handoff fine-tune from $FROM (gate $GATE)"
for sd in $SEEDS; do
    $PY train.py --name ${NAME}_s$sd --task tasks_slalom --detector noisy --envs 9 --eval-episodes 100 \
        --learning-rate 1e-4 --randomize --center-line-weight 0.5 --action-bound-penalty 1.0 \
        --steps $STEPS --seed $sd --back-lead-ins 1.0 --gate-lead-ins 1.0 --outward-starts 0.3 \
        --resume $FROM > logs/train_${NAME}_s$sd.log 2>&1 &
done
wait

echo "$(date) done detectors"
for sd in $SEEDS; do
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/${NAME}_s$sd/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_${NAME}_s$sd.log 2>&1
done

echo "$(date) missions"
for sd in $SEEDS; do
    for m in best final; do
        echo "== ${NAME}_s$sd $m"
        $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance --gate $GATE \
            --slalom runs/${NAME}_s$sd/${m}_model.zip --turnaround $TURN > logs/mission_${NAME}_s${sd}_$m.log 2>&1
        grep -vE "^\s+1[0-9]{4}:" logs/mission_${NAME}_s${sd}_$m.log | head -2
    done
done
echo "$(date) finished"

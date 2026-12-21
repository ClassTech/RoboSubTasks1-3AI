#!/bin/bash
# Fine-tunes the rate-mode slalom (TURN_MODE=rate) from tslalom_rate_s92r final, which was still improving when its
# learning rate reached 0 (241/300 missions, slalom weave about a third of the old slalom's). Two seeds, 3M steps,
# lr 1e-4 falling to 0, same starts and action bound, no weave cost. Then done detectors and missions with the
# rate-mode gate and the from-scratch turnaround.
#   tools/rate_slalom_ft.sh <gate .zip> > logs/rate_slalom_ft.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1 TURN_MODE=rate
PY=.venv/bin/python
GATE=$1; TURN=runs/tturn_scratch_s62/best_model.zip
FROM=runs/tslalom_rate_s92r/final_model.zip
SEEDS="93 94"

echo "$(date) rate-mode slalom fine-tune from $FROM, gate $GATE"
for sd in $SEEDS; do
    $PY train.py --name tslalom_rate_ft_s$sd --task tasks_slalom --detector noisy --envs 9 --eval-episodes 100 \
        --learning-rate 1e-4 --randomize --center-line-weight 0.5 --action-bound-penalty 1.0 \
        --steps 3e6 --seed $sd --back-lead-ins 1.0 --gate-lead-ins 1.0 \
        --resume $FROM > logs/train_tslalom_rate_ft_s$sd.log 2>&1 &
done
wait

echo "$(date) done detectors"
for sd in $SEEDS; do
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/tslalom_rate_ft_s$sd/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_tslalom_rate_ft_s$sd.log 2>&1
done

echo "$(date) missions"
for sd in $SEEDS; do
    for m in best final; do
        echo "== slalom rate ft s$sd $m"
        $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance --gate $GATE \
            --slalom runs/tslalom_rate_ft_s$sd/${m}_model.zip --turnaround $TURN > logs/mission_slalom_rate_ft_s${sd}_$m.log 2>&1
        grep -vE "^\s+1[0-9]{4}:" logs/mission_slalom_rate_ft_s${sd}_$m.log | head -2
    done
done
echo "$(date) finished"

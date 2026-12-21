#!/bin/bash
# Resumes tools/rate_slalom.sh's two slalom runs, which stopped at 2.9M (s91) and 3.3M (s92) of 6M steps when the
# session running them ended (2026-12-19). Each resumes from its latest checkpoint into a new run (…r), at the learning
# rate the original linear schedule had reached, for the remaining steps, so the decay ends at 0 as planned.
# Then done detectors and missions, as rate_slalom.sh.
#   tools/rate_slalom_resume.sh <gate .zip> > logs/rate_slalom_resume.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1 TURN_MODE=rate
PY=.venv/bin/python
GATE=$1; TURN=runs/tturn_scratch_s62/best_model.zip
RUNS="91:2900007 92:3300003"

echo "$(date) resuming rate-mode slalom, gate $GATE"
for r in $RUNS; do
    sd=${r%%:*}; done_steps=${r##*:}
    left=$((6000000 - done_steps))
    lr=$(echo "3e-4 * $left / 6000000" | bc -l)
    $PY train.py --name tslalom_rate_s${sd}r --task tasks_slalom --detector noisy --envs 9 --eval-episodes 100 \
        --learning-rate $lr --randomize --center-line-weight 0.5 --action-bound-penalty 1.0 \
        --steps $left --seed $((sd + 100)) --back-lead-ins 1.0 --gate-lead-ins 1.0 \
        --resume runs/tslalom_rate_s$sd/latest_model.zip > logs/train_tslalom_rate_s${sd}r.log 2>&1 &
done
wait

echo "$(date) done detectors"
for r in $RUNS; do
    sd=${r%%:*}
    $PY tools/train_done_detector.py --task tasks_slalom --policy runs/tslalom_rate_s${sd}r/best_model.zip --lead-ins 0.5 \
        --before-weight 3 --threshold 0.7 --confirm 3 --workers 10 > logs/done_tslalom_rate_s${sd}r.log 2>&1
done

echo "$(date) missions"
for r in $RUNS; do
    sd=${r%%:*}
    for m in best final; do
        echo "== slalom rate s${sd}r $m"
        $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance --gate $GATE \
            --slalom runs/tslalom_rate_s${sd}r/${m}_model.zip --turnaround $TURN > logs/mission_slalom_rate_s${sd}r_$m.log 2>&1
        grep -vE "^\s+1[0-9]{4}:" logs/mission_slalom_rate_s${sd}r_$m.log | head -2
    done
done
echo "$(date) finished"

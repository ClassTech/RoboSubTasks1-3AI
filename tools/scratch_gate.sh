#!/bin/bash
# Trains the gate skill from scratch on the MPC (2026-12): does a pilot that learns on the crisp sub weave?
# Every seed holds the action means inside +-1; each seed's yaw-wag cost is given on the command line.
#   First round:  tools/scratch_gate.sh 51:1e-4 52:0       (weave cost vs none)
#   Second round: tools/scratch_gate.sh 53:3e-5 54:5e-5    (middle costs)
# Settings otherwise as the first from-scratch gate (tgate3_s0: 4M steps, lr 3e-4) plus the later handoff
# starts. Then each policy's done detector, then missions on 300 starts with the other skills as they are.
#   tools/scratch_gate.sh 53:3e-5 54:5e-5 > logs/scratch_gate2.log 2>&1
set -u
cd "$(dirname "$0")/.."
export SUB_CONTROLLER=mpc OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python

echo "$(date) gate from scratch: $*"
for pair in "$@"; do
    sd=${pair%%:*}; wag=${pair#*:}
    $PY train.py --name tgate_scratch_s$sd --task tasks_gate --detector noisy --envs 9 --eval-episodes 100 \
        --steps 4e6 --learning-rate 3e-4 --randomize --center-line-weight 0.5 --gate-handoffs 0.5 \
        --action-bound-penalty 1.0 --yaw-wag-penalty $wag --seed $sd > logs/train_tgate_scratch_s$sd.log 2>&1 &
done
wait

echo "$(date) done detectors"
for pair in "$@"; do
    sd=${pair%%:*}
    $PY tools/train_done_detector.py --task tasks_gate --policy runs/tgate_scratch_s$sd/best_model.zip --mission-starts 0.5 \
        --threshold 0.7 --confirm 3 --workers 10 > logs/done_tgate_scratch_s$sd.log 2>&1
done

echo "$(date) missions"
for pair in "$@"; do
    sd=${pair%%:*}
    for m in best final; do
        echo "== tgate_scratch_s$sd $m"
        $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance \
            --gate runs/tgate_scratch_s$sd/${m}_model.zip > logs/mission_tgate_scratch_s${sd}_$m.log 2>&1
        grep -vE "^\s+1[0-9]{4}:" logs/mission_tgate_scratch_s${sd}_$m.log | tail -3
        echo "   gate-leg failures: $(grep -c 'during GATE' logs/mission_tgate_scratch_s${sd}_$m.log)"
    done
done
echo "$(date) finished"

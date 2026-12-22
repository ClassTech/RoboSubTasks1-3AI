#!/bin/bash
# Scores PID and MPC missions on varied physics (--randomize: mass 0.8-1.2x, drag 0.8-1.2x, inertia 0.7-1.3x,
# thrust 0.9-1.1x per start). The MPC plans with the nominal model, so this is its model mismatch.
# 300 starts from seed 10000, no dance. Logs: logs/varied_<name>.log
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
RATE="--gate runs/tgate_scratch_s81/best_model.zip --turnaround runs/tturn_scratch_s62/best_model.zip"
score() {   # name, extra args; the controller comes from the environment
    $PY tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance --randomize "${@:2}" \
        > logs/varied_$1.log 2>&1
}
echo "$(date) start"
SUB_VARY_GAINS=1 score pid_orig_gains &
SUB_VARY_GAINS=0 score pid_orig &
wait
SUB_CONTROLLER=mpc score mpc_orig &
SUB_CONTROLLER=mpc score mpc_rate $RATE --slalom runs/tslalom_rate_ft_s93/best_model.zip &
wait
SUB_CONTROLLER=mpc score mpc_hand $RATE --slalom runs/tslalom_hand_s95/best_model.zip
echo "$(date) finished"

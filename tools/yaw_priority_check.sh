#!/bin/bash
# Checks MPC_YAW_PRIORITY (on): the controller tests, then missions (nominal and varied physics) with the rate-command set
# and the original skills. Logs: logs/yawp_*.log
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 SUB_CONTROLLER=mpc MPC_YAW_PRIORITY=1
PY=.venv/bin/python
RATE="--gate runs/tgate_scratch_s81/best_model.zip --slalom runs/tslalom_hand_s95/best_model.zip --turnaround runs/tturn_scratch_s62/best_model.zip"
M="tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance"
echo "$(date) start"
$PY $M $RATE > logs/yawp_rate_nominal.log 2>&1 &
$PY $M > logs/yawp_orig_nominal.log 2>&1 &
wait
$PY $M $RATE --randomize > logs/yawp_rate_varied.log 2>&1 &
$PY $M --randomize > logs/yawp_orig_varied.log 2>&1 &
wait
$PY tools/compare_controllers.py --varied 100 > logs/yawp_controllers.log 2>&1
echo "$(date) finished"

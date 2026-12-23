#!/bin/bash
# The open items of 2026-12-22, on the MPC with yaw priority in the thrusters' ramp (MPC_YAW_PRIORITY, on by default):
#   1. the gate fine-tuned to hand over straight (tools/gate_handoff_ft.sh, seeds 83 and 84, handoff weights 3 and 6)
#   2. the slalom fine-tuned on the new controller behind the best of those gates (tslalom_yawp_s97/s98, 2M steps)
#   3. the best set scored with the MPC's preview on (MPC_PREVIEW=1), against off
#   tools/open_items_round.sh > logs/open_items_round.log 2>&1
set -u
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
PY=.venv/bin/python
TURN=runs/tturn_scratch_s62/best_model.zip

tools/gate_handoff_ft.sh 83:3 84:6
GATE=$($PY tools/pick_best.py logs/mission_tgate_hand_s83_best.log=runs/tgate_hand_s83/best_model.zip \
    logs/mission_tgate_hand_s83_final.log=runs/tgate_hand_s83/final_model.zip \
    logs/mission_tgate_hand_s84_best.log=runs/tgate_hand_s84/best_model.zip \
    logs/mission_tgate_hand_s84_final.log=runs/tgate_hand_s84/final_model.zip)
echo "$(date) gate picked: $GATE"

FROM=runs/tslalom_hand_s95/best_model.zip SLALOM_LEAD_SLALOM=runs/tslalom_hand_s95/best_model.zip \
    SLALOM_LEAD_GATE=$GATE SEEDS="97 98" NAME=tslalom_yawp STEPS=2e6 tools/slalom_handoff_ft.sh
SLALOM=$($PY tools/pick_best.py logs/mission_tslalom_yawp_s97_best.log=runs/tslalom_yawp_s97/best_model.zip \
    logs/mission_tslalom_yawp_s97_final.log=runs/tslalom_yawp_s97/final_model.zip \
    logs/mission_tslalom_yawp_s98_best.log=runs/tslalom_yawp_s98/best_model.zip \
    logs/mission_tslalom_yawp_s98_final.log=runs/tslalom_yawp_s98/final_model.zip)
echo "$(date) slalom picked: $SLALOM"

echo "$(date) preview"
SET="--gate $GATE --slalom $SLALOM --turnaround $TURN"
M="tools/score_tasks_mission.py --episodes 300 --seed 10000 --workers 10 --no-dance"
SUB_CONTROLLER=mpc MPC_PREVIEW=1 $PY $M $SET > logs/open_preview_on.log 2>&1 &
SUB_CONTROLLER=mpc MPC_PREVIEW=1 $PY $M $SET --randomize > logs/open_preview_on_varied.log 2>&1 &
wait
SUB_CONTROLLER=mpc $PY $M $SET --randomize > logs/open_preview_off_varied.log 2>&1 &
SUB_CONTROLLER=mpc MPC_PREVIEW=1 $PY $M > logs/open_preview_on_orig.log 2>&1 &
wait
for f in open_preview_on open_preview_on_varied open_preview_off_varied open_preview_on_orig; do
    echo "== $f: $(grep '/300' logs/$f.log) $(grep median logs/$f.log)"
done
echo "$(date) finished"

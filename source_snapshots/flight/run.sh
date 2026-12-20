#!/bin/bash
set -eo pipefail
BASE="$HOME/RD_ECMH_Gazebo_E13"
PROJECT="$HOME/Aerial-Social-Navigation/P09_literature/UncertaintyAware_DRL_CrowdNav-main"
CODE="$(cd "$(dirname "$0")" && pwd)"
OUT="${E14_TRIAL_DIR:?Missing E14_TRIAL_DIR}"
: "${E14_METHOD:?Missing E14_METHOD}"
: "${E14_SCENARIO:?Missing E14_SCENARIO}"
C=rd_ecmh_px4_gui
mkdir -p "$OUT/eval" "$OUT/E13_5_Offboard"
export HB04_OUT="$OUT"
cp "$CODE"/*.py "$OUT/"
cp "$E14_SCENARIO" "$OUT/scenario.json"
cp "$BASE/E13_5_Offboard/offboard_test.py" "$OUT/offboard_reference.py"
sudo -n true
sudo docker exec -i "$C" sh -c 'cat > /tmp/e1326_world.py' < "$OUT/world.py"
CTRL_PID=""
cleanup(){
    touch "$OUT/stop"
    if [ -n "$CTRL_PID" ]; then kill "$CTRL_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
(
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate crowdnav39
    cd "$PROJECT"
    export PYTHONPATH="$PWD/baselines:$PWD:${PYTHONPATH:-}"
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
    export P09_CHECKPOINT="$PWD/p09_results/3d/No_pred_3d.pt" P09_ROBOT_RADIUS=0.40 P09_PED_RADIUS=0.35 P09_LOCK_Z=0 E10_MODE="$E14_METHOD"
    if [ "$E14_METHOD" = risk_goal ]; then export E10_MODE=ecmh_goal; fi
    export PYTHONHASHSEED=0
    export P107_MONITOR_DIR="$OUT/eval" P107_EVAL_LOG="$OUT/evaluation.log" P09_EPISODE_CSV="$OUT/unused.csv"
    exec python -u "$OUT/controller.py"
) > "$OUT/controller.log" 2>&1 &
CTRL_PID=$!
RC=0
for i in $(seq 1 120); do
    [ -f "$OUT/ready" ] && break
    if ! kill -0 "$CTRL_PID" 2>/dev/null; then break; fi
    sleep 1
done
if [ ! -f "$OUT/ready" ]; then
    echo 'CONTROLLER NOT READY'; tail -30 "$OUT/controller.log"; RC=1
else
    echo 'CONTROLLER READY — STARTING PILOT'
    set +e
    (
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        while [ "${CONDA_SHLVL:-0}" -gt 0 ]; do conda deactivate; done
        unset PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
        source /opt/ros/humble/setup.bash
        source "$BASE/px4_ros_ws/install/local_setup.bash"
        export ROS_DOMAIN_ID=83 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
        cd "$OUT"
        exec /usr/bin/python3 -u flight.py
    ) 2>&1 | tee "$OUT/flight.log"
    RC=${PIPESTATUS[0]}
    set -e
fi
touch "$OUT/stop"
set +e
wait "$CTRL_PID"
CTRL_RC=$?
set -e
CTRL_PID=""
echo "Flight exit=$RC Controller exit=$CTRL_RC"
tail -20 "$OUT/controller.log"
if [ -f "$OUT/pilot_summary.json" ]; then cat "$OUT/pilot_summary.json"; fi
printf '%s\n' "$RC $CTRL_RC" > "$OUT/exit_codes.txt"
if [ "$RC" -ne 0 ] || [ "$CTRL_RC" -ne 0 ]; then exit 1; fi

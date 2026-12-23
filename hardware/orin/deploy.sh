#!/usr/bin/env bash
# Sends the robot program to the Jetson and builds it there (hardware/orin/README.md).
# The PC keeps the one source tree (git); the Jetson gets only what the robot needs, under
# ~/robost with the same folder layout, and builds for its own CPU.
#
#   hardware/orin/deploy.sh [options] [user@]host     host: this argument, else $ORIN_HOST
#
#   (no option)      send the changed files, build on the Jetson
#   --no-build       only send
#   --firmware       also build the bridge firmware here and flash every Nucleo plugged into
#                    the Jetson by USB (needs stlink-tools there)
#   --run "CMD"      afterwards run CMD in the Jetson's build folder, e.g. --run "./spine_test"
#   --pull-logs      only fetch the Jetson's CSV logs into runs/robot/
#   --pull-config    only fetch the Jetson's robot.conf (calibrate writes it there)
#   --push-config    send this robot.conf even when the Jetson's differs (keeps a .bak there)
#
# robot.conf: calibrate runs on the Jetson and writes the offsets into its copy. A deploy
# never overwrites a robot.conf that differs from the PC's: it shows the difference instead;
# take the Jetson's with --pull-config (then commit it), or send yours with --push-config.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
REMOTE_DIR=robost                     # under the Jetson user's home
MUJOCO_VERSION=${MUJOCO_VERSION:-3.11.0}
CONF=hardware/orin/config/robot.conf

host=${ORIN_HOST:-}
build=1 firmware=0 pull_logs=0 pull_config=0 push_config=0 run=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --no-build) build=0 ;;
    --firmware) firmware=1 ;;
    --run) run=${2:?--run wants a command}; shift ;;
    --pull-logs) pull_logs=1 ;;
    --pull-config) pull_config=1 ;;
    --push-config) push_config=1 ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    -*) echo "deploy.sh: unknown option $1" >&2; exit 2 ;;
    *) host=$1 ;;
  esac
  shift
done
[[ -n $host ]] || { echo "deploy.sh: give the Jetson as [user@]host or set ORIN_HOST" >&2; exit 2; }
cd "$REPO"

if (( pull_logs )); then
  mkdir -p runs/robot
  rsync -av "$host:$REMOTE_DIR/hardware/orin/logs/" runs/robot/
  exit 0
fi
if (( pull_config )); then
  [[ -f $CONF ]] && cp "$CONF" "$CONF.bak"
  rsync -av "$host:$REMOTE_DIR/$CONF" "$CONF"
  echo "robot.conf from $host -> $CONF (previous copy: $CONF.bak); git diff shows the change"
  exit 0
fi

# --- send -------------------------------------------------------------------------------
paths=(
  ./src/robost/mpc/CMakeLists.txt ./src/robost/mpc/include ./src/robost/mpc/src
  ./src/robost/mpc/tests ./src/robost/mpc/scenarios
  ./src/robost/leg_test/cpp/robstride.hpp ./src/robost/leg_test/cpp/robstride.cpp
  ./hardware ./assets/robost_hw/knee_linkage.csv
)
model=runs/mpc/scene_flat.mjb
if [[ -f $model ]]; then
  paths+=("./$model")
else
  echo "warning: $model missing (python src/robost/mpc/export_scene.py writes it)" >&2
fi
echo "== sending to $host:~/$REMOTE_DIR"
ssh "$host" "mkdir -p $REMOTE_DIR/third_party"
rsync -azR --delete --info=stats1 \
  --exclude 'build*/' --exclude 'logs/' --exclude '__pycache__/' --exclude '*.bak' \
  --exclude "/$CONF" \
  "${paths[@]}" "$host:$REMOTE_DIR/"

# The OSQP / QDLDL sources the PC build fetched: the Jetson then builds without internet.
for dep in osqp qdldl; do
  src=src/robost/mpc/build/_deps/$dep-src
  if [[ -f $src/CMakeLists.txt ]]; then
    rsync -az --delete --exclude .git "$src/" "$host:$REMOTE_DIR/third_party/$dep/"
  fi
done

# robot.conf: only when the Jetson has none, the same, or --push-config.
remote_conf=$(ssh "$host" "cat $REMOTE_DIR/$CONF 2>/dev/null" || true)
if [[ -z $remote_conf ]]; then
  rsync -a "$CONF" "$host:$REMOTE_DIR/$CONF"
  echo "robot.conf sent (first time)"
elif ! diff -q <(printf '%s\n' "$remote_conf") "$CONF" >/dev/null; then
  if (( push_config )); then
    ssh "$host" "cp $REMOTE_DIR/$CONF $REMOTE_DIR/$CONF.bak"
    rsync -a "$CONF" "$host:$REMOTE_DIR/$CONF"
    echo "robot.conf sent (the Jetson's old one: $CONF.bak there)"
  else
    echo "== robot.conf on the Jetson differs from the PC's (calibrate?), NOT replaced:"
    diff -u --label "jetson:$CONF" --label "pc:$CONF" <(printf '%s\n' "$remote_conf") "$CONF" || true
    echo "   keep the Jetson's: deploy.sh --pull-config $host  |  send the PC's: --push-config"
  fi
fi

# --- build on the Jetson ----------------------------------------------------------------
if (( build )); then
  echo "== building on $host"
  ssh "$host" "MUJOCO_VERSION=$MUJOCO_VERSION bash -s" <<'EOF'
set -euo pipefail
cd ~/robost/hardware/orin
args=()
for d in "$HOME/opt/mujoco-$MUJOCO_VERSION" "$HOME/.mujoco/mujoco-$MUJOCO_VERSION"; do
  if [[ -f $d/include/mujoco/mujoco.h ]]; then args+=("-DMUJOCO_DIR=$d"); break; fi
done
log=~/robost/hardware/orin/build.log
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "${args[@]}" > "$log" 2>&1 \
  || { tail -30 "$log"; echo "cmake configure failed (whole log: $log)"; exit 1; }
if ! cmake --build build -j"$(nproc)" >> "$log" 2>&1; then
  grep -E "error|Error" -A3 "$log" | head -40
  echo "build failed (whole log: $log)"
  exit 1
fi
grep -E "warning:" "$log" | head -20 || true
ctest --test-dir build --output-on-failure 2>&1 | tail -4
echo "built in ~/robost/hardware/orin/build: rs06_robot spine_test motor_check calibrate imu_test pad_test"
EOF
fi

# --- bridge firmware --------------------------------------------------------------------
if (( firmware )); then
  echo "== bridge firmware"
  fw=hardware/stm32_spine
  (cd "$fw" && cmake --preset default >/dev/null && cmake --build --preset default -j)
  scp "$fw/build/spine.bin" "$host:$REMOTE_DIR/$fw/spine.bin"
  ssh -t "$host" "bash $REMOTE_DIR/$fw/scripts/flash.sh --all $REMOTE_DIR/$fw/spine.bin"
fi

if [[ -n $run ]]; then
  echo "== $run"
  ssh -t "$host" "cd $REMOTE_DIR/hardware/orin/build && $run"
fi

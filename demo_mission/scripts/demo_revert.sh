#!/bin/bash
# Demo-day fallback: put back the last versions that RAN on the robot (2026-12-18 11:59 mission), piece by piece.
# Nothing is committed or lost: `demo_revert.sh latest` brings the newest code back.
#
#   demo_revert.sh nav        driving costs back (backward / sideways penalties, reverse speed)   -> restart NAVIGATION
#   demo_revert.sh inflation  safety band back to 18 cm (was raised to 20)                        -> restart NAVIGATION
#   demo_revert.sh hole       hole-box scan + pull-out of a wedged cube back                      -> restart MISSION layer
#   demo_revert.sh escape     "slide clear when wedged" + "go on with the same plan" back         -> restart MISSION layer
#   demo_revert.sh all        all four                                                            -> restart BOTH
#   demo_revert.sh latest     newest code again                                                   -> restart BOTH
#   demo_revert.sh status     what is active now
set -e
SRC=~/ros2_ws/src
TESTED=5c62c1c          # last commit whose code ran on the robot
cd "$SRC"

MPPI=navigation/config/nav2_controller_mppi.yaml
NAVP=navigation/config/nav2_params.yaml
HOLE=demo_mission/demo_mission/skills_impl.py
ESC="demo_mission/demo_mission/skill_server.py demo_mission/demo_mission/mission_manager.py"

status() {
  for f in $MPPI $NAVP $HOLE $ESC; do
    if git diff --quiet HEAD -- "$f"; then echo "  newest   $f"; else echo "  REVERTED $f"; fi
  done
}

build() {
  cd ~/ros2_ws
  set +e; source install/setup.bash 2>/dev/null; set -e
  colcon build --packages-select navigation demo_mission 2>&1 | tail -1
  cd "$SRC"
}

case "${1:-status}" in
  nav)       git checkout $TESTED -- $MPPI;                 build; echo "driving costs reverted: RESTART NAVIGATION" ;;
  inflation) git checkout $TESTED -- $NAVP;                 build; echo "safety band back to 18 cm: RESTART NAVIGATION" ;;
  hole)      git checkout $TESTED -- $HOLE;                 build; echo "hole code reverted: RESTART THE MISSION LAYER" ;;
  escape)    git checkout $TESTED -- $ESC;                  build; echo "escape / same-plan recovery reverted: RESTART THE MISSION LAYER" ;;
  all)       git checkout $TESTED -- $MPPI $NAVP $HOLE $ESC; build; echo "all reverted to the 11:59 state: RESTART NAVIGATION AND THE MISSION LAYER" ;;
  latest)    git checkout HEAD -- $MPPI $NAVP $HOLE $ESC;   build; echo "newest code active: RESTART NAVIGATION AND THE MISSION LAYER" ;;
  status)    ;;
  *)         sed -n 2,12p "$0"; exit 1 ;;
esac
status

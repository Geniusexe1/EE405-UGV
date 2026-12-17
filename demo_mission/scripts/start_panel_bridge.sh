#!/bin/zsh
# Start the HTTP bridge for the PC control panel (port 8770) if it is not running. Safe to call again.
#   ~/ros2_ws/src/demo_mission/scripts/start_panel_bridge.sh          start (prints the address and the token)
#   ~/ros2_ws/src/demo_mission/scripts/start_panel_bridge.sh stop     stop (by its saved PID)
# From the PC:  ssh ubuntu@<robot ip> '~/ros2_ws/src/demo_mission/scripts/start_panel_bridge.sh'
# The bridge can START and STOP the robot software and SEND COMMANDS, so every request needs the token in
# ~/panel_logs/token (made on the first start). Anyone on the same network who has the token can drive the robot.
PIDF=$HOME/panel_logs/bridge.pid
TOKF=$HOME/panel_logs/token
mkdir -p $HOME/panel_logs
if [ "$1" = "stop" ]; then
  [ -f $PIDF ] && grep -qa panel_bridge.py /proc/"$(cat $PIDF)"/cmdline 2>/dev/null && kill "$(cat $PIDF)" && echo "bridge stopped" || echo "bridge was not running"
  rm -f $PIDF; exit 0
fi
[ -f $TOKF ] || { python3 -c "import secrets; print(secrets.token_hex(8))" > $TOKF; chmod 600 $TOKF; }
# the pid file must point at a live panel_bridge (after a reboot the number can belong to another program)
if [ -f $PIDF ] && grep -qa panel_bridge.py /proc/"$(cat $PIDF)"/cmdline 2>/dev/null; then
  echo "bridge already running (PID $(cat $PIDF)) on port 8770, token $(cat $TOKF)"; exit 0
fi
source $HOME/.zshrc >/dev/null 2>&1
source $HOME/ros2_ws/install/setup.zsh
nohup python3 $HOME/ros2_ws/src/demo_mission/scripts/panel_bridge.py --host 0.0.0.0 >> $HOME/panel_logs/bridge.log 2>&1 &
echo $! > $PIDF
sleep 3
if kill -0 "$(cat $PIDF)" 2>/dev/null; then
  echo "bridge started (PID $(cat $PIDF))"
  echo "addresses: $(hostname -I)   port 8770   token $(cat $TOKF)"
else
  echo "bridge FAILED to start, see ~/panel_logs/bridge.log"; tail -5 $HOME/panel_logs/bridge.log
fi

# Team 5 control panel

![Mission tab (screenshot taken against the bridge simulator)](../docs/media/control_panel_mission.png)

A control panel for the EE405 Team 5 robot that runs on a laptop and opens in the browser. The robot needs only one small HTTP bridge; everything heavy runs on the laptop.

## What it does
- **Mission:** the plan as lit step keys, the latest zone picture with what the vision model found, a plain-English caption, the live arena map, and a picture per zone (full scan or quick look).
- **Drive:** hold-to-drive (W/S, A/D strafe, Q/E turn) with a 0.4 s robot-side cut-off, arm poses, servo nudging, and running a single skill (goto, scan, pick, place, press the button).
- **Calibrate:** arm check, camera latency and speech checks with live output.
- **Record:** rosbag with topic presets and automatic size and disk limits; copy bags to the laptop.
- **Stats:** RAM and CPU per robot module, GPU, temperatures and battery; "Export for slides" writes charts and a summary.
- **Console:** SSH terminals to the robot with tabs and split panes.
- **Arena:** guided remapping of a new arena (mapping, map save with backup) and a zone recorder session for zone poses, reference scans and wall readings.
- **Log:** the robot's log in plain English. Robot speech plays on the laptop, and you hold Space to talk.
- **STOP:** on every screen, and Esc (Shift+Esc inside a terminal).

## Run it
1. On the laptop: `py -3 -m pip install aiohttp paramiko requests sounddevice numpy pillow`
2. Double-click `Robot Panel.bat`. Enter the robot's address and SSH password; the panel starts the robot bridge for you. The password is only kept in memory.
3. Close it with the Quit button or `Close panel.bat`. The robot keeps running.

## Layout
- `server.py`, `panel/`: the laptop server (proxy, WebSocket hub, recorder, SSH, speech, export).
- `web/`: the page. Plain HTML/CSS/JS with no build step; libraries are vendored in `web/vendor/`.
- `robot/scripts/`: the robot bridge (`panel_bridge.py`, `panel_extras.py`, tests). The copies that run on the robot live in `demo_mission/scripts/`; the files here mirror them as of the final demo. `robot/scripts/PANEL_BRIDGE_CHANGES.md` lists every endpoint.
- `test/`: a fake robot bridge and fake SSH for developing without the robot. `tests/`: pytest (`py -3 -m pytest tests -q`). The bridge tests in `robot/scripts/tests/` use Linux process groups and run on the robot (`python3 -m pytest tests -q` in `robot/scripts`).
- `docs/`: the design, the build plan, screenshots, and open follow-ups (`docs/panel-v2-followups.md`).

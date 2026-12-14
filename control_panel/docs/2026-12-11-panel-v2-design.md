# Team 5 Robot Panel v2: design

## Intent
EE405 capstone control panel for the team 5 mobile manipulator. It must be impressive enough for a YouTube demo
and a final presentation, and it must make obvious, at a glance, what the robot is doing and why. It is also the
team's day-to-day tool: bring-up, driving by hand, calibration, recording, a terminal, and stats for the slides.

## Goals
- Mission view: plan as a stack of step cards; done = greyed + tick, current = highlighted/animated, next = plain.
  Human sentences, never raw JSON ("Picked blue from zone 2 in 12.8 s, moved 1.2 cm to line up").
- Live map: arena PNG drawn crisply (vector-styled walls), zones, every world item (cubes in their colour, pictures,
  hole, button), robot pose + heading + trail, current goal highlighted. Click-drag to set the pose.
- Zone cards: latest photo per zone from ~/vlm_debug/frames/<t>_<zone>.jpg, the boxed version (last_boxes.jpg) for
  the newest request, and a sentence of what the VLM / world model knows about that zone.
- Reliable bring-up / take-down: per-part start / stop / restart / FORCE STOP. Stop = SIGINT, then SIGTERM after
  5 s, SIGKILL after 10 s, then sweep stray nodes by process name (works for parts started in a terminal too).
- Recording: rosbag2 start/stop with topic checkboxes and presets (Navigation, Mission, Arm, Debug, Everything
  except camera). Camera topics off by default (disk 1.3 GB free); size + free-disk shown live; auto-stop at 500 MB.
- Drive tab (teleop): WASD / arrows / on-screen pad, speed slider (default 0.15 m/s, 0.5 rad/s), dead-man: moves
  only while a key/button is held, bridge zeroes cmd_vel if no teleop message for 0.4 s. Named arm poses
  (arm_poses.yaml), gripper open/close, single skills.
- Calibrate tab: arm_check (read-only), servo table (commanded vs real pulse, voltage, temperature), guided
  arm_calib runs in the Console tab (it is interactive), camera latency check.
- Stats: per-module CPU % and RAM MB (nav, yolo, vlm, planner/ollama, mission, speech, bridge), GPU %, SoC temp,
  battery, disk, every 2 s. Sampled cheaply on the robot from /proc; stored on the laptop as CSV per session
  plus a mission summary JSON (command, plan time, per-step durations, retries, result). Live charts + an
  "Export for slides" button (PNG charts + summary table).
- Console tab: real terminals to the robot in the page (xterm.js), tabs + split panes like Terminator, each pane
  its own SSH session from the laptop (paramiko). Quick buttons: topic list, htop, tail logs.
- Speech: robot TTS plays on the laptop; push-to-talk (hold Space or button) to the robot's ASR.
- QoL: keyboard shortcuts (Esc = STOP everywhere, Space = talk, 1-6 tabs), command history + presets, toasts for
  every action result, reconnect automatically, battery warning banner, presentation mode (big type, hides
  dev tabs), mission replay from the saved session, dark theme.

## Non-goals
- No ROS on the laptop. No video streaming (stills on demand only).
- No new heavy process on the robot (no web framework, no database, no OpenCV in the bridge).

## Anti-goals (failure even if it works)
- STOP ever hidden, slow, or behind a dialog.
- Teleop that keeps driving when the page/connection dies.
- Anything that noticeably costs the robot RAM/CPU while it plans (budget: bridge < 100 MB, < 3 % CPU idle).
- Filling the robot disk.

## Constraints
- Robot: Jetson Orin, 8 GB RAM (~260 MB spare while planning), disk 98 % full, ROS 2 Humble, zsh env.
- Existing bridge: panel_bridge.py (HTTP :8770, token). TTS :8766, ASR :8765 unchanged.
- The user approved changing panel_bridge.py; the robot-side Claude must be told what changed.

## Approaches considered
1. Keep tkinter, restyle. Cheap, but cannot reach "YouTube-worthy" (no smooth animation, poor charts, no terminal).
2. Local web app: Python server on the laptop (serves the page, proxies the bridge, SSH terminals, TTS/mic, stats
   storage) + a single-page UI in the browser. Polished UI, xterm.js terminals, charts. **Chosen.**
3. Electron/Tauri desktop app. Same UI quality, but a heavy toolchain for no gain over a browser tab.

## Architecture (chosen)
- Laptop: `server.py` (stdlib http + websockets via `websockets` lib or aiohttp; paramiko for SSH) on
  http://localhost:8800. Polls the bridge, keeps history, writes stats CSV, exposes one WebSocket to the page.
- Page: one HTML/JS/CSS app, no build step (vendor libs from CDN pinned versions: xterm.js, a chart lib).
- Robot: panel_bridge.py gains /zones (latest photo per zone + boxed image), /stats (per-module /proc sampling),
  /bag/start /bag/stop /bag/status /topics, /teleop (with 0.4 s watchdog), /arm/pose, /gripper, /servos,
  /force_stop, /restart; better process stopping.

## Left to the builder
Exact colours/typography (user picks one of three looks), chart library, file layout.

# Panel bridge changes (for the robot-side Claude)

Mirror of the files that live in `~/ros2_ws/src/demo_mission/scripts/` on the robot. Deploy with pscp.

## Task 1: process control
- New `panel_extras.py` (psutil only, no rclpy): `PART_PATTERNS`, `stop_group(pgid, log)`, `find_part_pids(part, exclude)`, `force_stop(part)`.
- `panel_bridge.py`: `stop_part` (and `POST /down`) now uses `stop_group`: SIGINT, SIGTERM after 5 s, SIGKILL after 10 s (was SIGINT, SIGKILL after 15 s). The `signal` import is gone.
- New `POST /force_stop {"what"}` -> `{"ok": true, "killed": [pids]}`: SIGINT to every process whose command line matches the part's patterns (also ones started by hand), SIGKILL after 3 s for survivors.
- New `POST /restart {"what"}`: stop (polite if the panel started it, else force), wait until the part's processes and ready node are gone (max 15 s, then force), start. Runs in a background thread; the request returns at once.
- `panel_bridge.py` needs `panel_extras.py` next to it. Tests: `tests/test_panel_extras.py` (run on the robot, patterns monkeypatched to a dummy token).

## Task 2: stats sampler -- `GET /stats`
- `panel_extras.StatsSampler` (thread, period 2 s, psutil + /proc + /sys only; Process objects cached by pid) and `classify(cmdline)`.
- Modules: `nav, yolo, vision (vlm_detector), planner (llm_planner), ollama, mission (mission_manager/skill_server/world_model), speech (tts/asr/whisper), bridge, other_ros` (any other ROS process).
- `GET /stats` ->
  `{"t": unix, "modules": {"nav": {"cpu": %_of_one_core, "ram_mb": rss_sum, "procs": n}, ...all 9 names...}, "cpu_total": %, "ram_used_mb", "ram_total_mb", "gpu": % (gpu.0/load / 10), "temps": {"cpu","gpu","soc"} (deg C), "disk_free_mb", "battery_v"}`.
  A reading that is not available is `null` (never an error). The first sample after a bridge start shows cpu 0.
  Young processes (< 30 s) are classified again each sample because `zsh -ic exec ...` changes the command line.

## Task 3: teleop watchdog + arm
- `panel_extras.TeleopGate(publish, now)`: clamps |vx|,|vy| <= 0.30, |wz| <= 1.0; its watchdog thread (`start_watchdog()`, 50 ms steps, asleep while nobody drives; a permanent 20 Hz ROS timer cost 4 % of a core, so it is NOT a ROS timer) calls `tick()`, which publishes zero 3 times when no message arrived for 0.4 s (so wheels stop within ~0.45 s). It publishes only after it was given a command, so it never fights navigation. `/stop` also calls `halt()`.
- `POST /teleop {"vx","vy","wz"}` -> `{"ok": true, "vx", "vy", "wz"}` (the clamped values sent, on `/controller/cmd_vel`). 400 if not finite numbers, **409 while the mission state is EXPLORING, PLANNING or EXECUTING**. All-zero message = stop now.
- `GET /arm/poses` -> `["default", "nav", ...]` (names from `config/arm_poses.yaml` with a complete servos 1-5 set inside 0..1000, plus `default` = vendor start pose as in `arm_pose.py`).
- `POST /arm/pose {"name", "seconds": 2.0}` -> `{"ok": true, "name", "seconds", "servos": {"1": pulse, ...}}`; moves servos **1-5 only** (never the gripper) on `/servo_controller` (ServosPosition, `position_unit='pulse'`); seconds clamped 0.3..10. 400 unknown pose (body lists `poses`).
- `POST /arm/jog {"id": 1..5|10, "delta": +-int}` -> `{"ok": true, "id", "position"}`; target = last commanded pulse + delta (last commanded is tracked by a subscription to `/servo_controller`, so commands from other nodes count; if never commanded the servo is read once from the bus), clamped to 50..950, 0.5 s move; |delta| is capped at 100, and a servo already outside 50..950 (the `nav` pose has servo 3 at 985) may move inwards or stay, never jumps or goes further out. 400 bad id/delta.
- Both arm POSTs: **409 during an active mission** (same states as teleop); **503** `{"error"}` when `/servo_controller` has no listener (navigation / arm controller not running) or the position is unknown.
- `GET /servos` -> `[{"id", "commanded", "actual", "voltage_v", "temp_c"}]` for ids 1,2,3,4,5,10 via `/ros_robot_controller/bus_servo/get_state` (one request per servo, same shape as `arm_check.py`); `commanded` is `null` if nothing was commanded since the bridge started, other fields `null` if a servo did not answer. If the service is not there: **503** `{"error": "... is navigation running?"}`.
- The servo message packages are imported in a try/except: if missing, the bridge still runs and the arm endpoints answer 503.

## Task 4: recording (rosbag)
- `panel_extras.BagRecorder`, `BagGuard(max_mb=500, min_free_mb=400)`; one recording at a time, bags in `~/bags/<YYYYmmdd_HHMMSS>[_<name>]`, started as `zsh -ic 'exec ros2 bag record -o <path> <topics>'` in its own process group (log: `~/panel_logs/bag.log`). Stop = SIGINT to the group (rosbag2 closes the bag cleanly; SIGTERM/SIGKILL escalation as for parts). A watcher checks size and free disk every second and stops the recording itself.
- `GET /bag/topics` -> `[{"name", "type"}]` (every topic the bridge's node sees).
- `POST /bag/start {"topics": ["/rosout", ...], "name": "x"}` -> `{"ok": true, "name": "<dir name>"}`. Topics must look like `/a/b`, name (optional) `^[\w-]+$`, else 400; **409** if already recording / previous one still finishing / free disk < 400 MB.
- `GET /bag/status` -> `{"recording": bool, "name": str|null, "seconds", "size_mb", "topics": [], "stopped_reason": str|null}`. `stopped_reason` stays after a stop until the next start: `"stopped"`, `"bag reached 500 MB"`, `"robot disk almost full (N MB free)"`, `"recorder exited (code N)"`.
- `POST /bag/stop` -> `{"ok": true}` (409 if not recording). `GET /bag/list` -> `[{"name", "size_mb", "t"}]` newest first. `POST /bag/delete {"name"}` (name `^[\w-]+$`, must be a directory directly in `~/bags`; 400 bad name, 404 missing, 409 if it is the active recording) -> `{"ok": true}`.

## Task 5: zone pictures
- `GET /zones` -> `{"zones": {"zone_1": {"file": "<unix>_zone_1.jpg", "t": unix, "kind": "scan"|"glance"}, ...}, "last": {"zone", "t", "model", "latency_s", "detections": [{"label", "conf", "box_2d": [ymin, xmin, ymax, xmax]}]} | null}`. Newest `~/vlm_debug/frames/<t>_<zone>.jpg` or `<t>_<zone>_glance.jpg` per zone (quick-look "glance" and full-scan pictures of a zone compete on time, newest wins; `kind` says which: `glance` = quick look, `scan` = full scan; on equal times the quick look wins) (a `nozone` entry appears when such frames exist); `last` from `~/vlm_debug/last_response.json` (`t` = its mtime; `zone` = first detection's zone, else the newest frame's zone). boxes are 0-1000.
- `GET /zone_img?file=<name>` -> `image/jpeg`; `<name>` must fullmatch `\d+_(zone_\d|nozone)(_[a-z]+)?\.jpg` (ASCII; the optional suffix is e.g. `_glance`; no dots, slashes or capitals elsewhere), or `last` (= `last.jpg`), `last_boxes` (= `last_boxes.jpg`). 400 for anything else (no path traversal possible), 404 if missing. `?token=` in the URL works for `<img>` tags as everywhere.

Tests: `tests/test_panel_extras.py` (106 tests, run on the robot in a scratch copy; none publishes to a ROS topic or touches a real process).

## Review fixes (bridge exit, safety)
- `main()` now handles SIGTERM/SIGINT itself (`rclpy.init(signal_handler_options=NO)`, `spin_once` loop): on exit it closes the HTTP server (frees port 8770 for the next bridge), zeroes the wheels if teleop was active (`TeleopGate.stop()`, 5 zero messages) and stops a running recording with SIGINT so rosbag2 writes `metadata.yaml` (waits 5 s, then SIGKILL) -- `panel_extras.graceful_exit`. A recording no longer outlives the bridge unguarded.
- A bag stop (`POST /bag/stop`, guard stop) gives the recorder 15 s after SIGINT before SIGTERM and 25 s before SIGKILL (`stop_group(term_after, kill_after)`).
- The bag guard thread logs errors and keeps going; after 3 failed checks in a row it stops the recording (`stopped_reason` "recording monitor failed").
- The mission becoming active (EXPLORING/PLANNING/EXECUTING) and `POST /command` call `teleop.halt()`.
- Huge numbers (`10**400`) in /teleop or /arm/jog are a 400, not a 500.

## Final review fixes
- `POST /teleop` answers **409 `{"error": "just stopped: wait a moment before driving again"}`** for 0.5 s after `POST /stop` when the command is non-zero. A `/teleop` request the browser had already sent can reach the bridge after `/stop` and would re-arm the wheels for up to 0.4 s. An all-zero command is still accepted during that time. `TeleopGate.stopped()` (called by `stop_everything_moving`) records the time (injectable `now`, `holdoff=0.5`); `command()` raises `panel_extras.JustStopped`, which the HTTP handler turns into the 409. `halt()` (mission became active, `/command`) does not start the hold-off.
- The mission state topic: only a JSON object is kept as the state dict. A plain string, a JSON string, a list or a number becomes `{"state": <text>}` (`panel_extras.parse_state`), so `/status` and `mission_active` never raise on an odd payload.

## Task 6: remap the arena + record zone poses (Arena tab of the panel)
- **New part `slam`** in `PARTS`: `ros2 launch slam slam.launch.py`, ready node `slam_toolbox` (from `slam/launch/include/slam_base.launch.py`). Shows up in `/status` `running` like the others; `POST /up|/down|/force_stop|/restart {"what":"slam"}` work. `PART_PATTERNS['slam']` = slam.launch.py, slam_toolbox + the base (controller, lidar, camera: slam.launch.py includes robot.launch.py).
- **409 rules** (`panel_extras.part_conflict`): `/up slam` while navigation is ready or starting; `/up nav`, `/up all` and `/restart nav|all` while mapping is ready or starting. Mapping and navigation both start the base and the lidar. `start()` also refuses (returns the message) as a second line of defence.
- `GET /live_map.png` (grey PNG, unknown 205 / free 254 / occupied 0, row 0 = TOP, like `/map.png`) and `GET /live_map_meta` -> `{"resolution","origin":[x,y],"width","height","pose":null,"t","note"}`. `/map` (OccupancyGrid, latched QoS) is subscribed ONLY while one of them is requested and dropped after 6 s without a request (same timer as the camera); the PNG is rendered once per map message with zlib only (no numpy/OpenCV). 503 `{"error"}` if nothing publishes `/map`. `pose` is always `null` (no cheap pose source while mapping; the panel does not need it).
- `POST /map/save {"name":"arena"}` (name `^[\w-]+$`, default `arena`): 400 bad name, 409 if mapping is not running or a save is under way. Copies the existing `slam/maps/<name>.pgm|.yaml` to `<name>.<YYYYmmdd_HHMMSS>.bak.pgm|.yaml`, runs `zsh -ic 'ros2 run nav2_map_server map_saver_cli -f ~/ros2_ws/src/slam/maps/<name> --ros-args -p map_subscribe_transient_local:=true'` (timeout 30 s), checks both files are new, reloads the cached `/map.png` and `/status` `map` meta (when name is `arena`) -> `{"ok": true, "files": ["arena.pgm","arena.yaml"], "backup": [...]}`. On failure the old files are put back and the answer is 500 `{"error"}`. `MapCache` in panel_bridge.py replaces the one-time load in `serve()`.
- **Zone recorder** (`panel_extras.RecorderSession`): `POST /zones/session {"on": true}` starts `zsh -ic 'exec ros2 run demo_mission zone_recorder'` with stdin=PIPE, own process group, `PYTHONUNBUFFERED=1` (piped stdout is block-buffered otherwise); **409 unless `amcl` is up**. `{"on": false}` sends `q`, closes stdin, then `stop_group`. `GET /zones/session` -> `{"on": bool, "lines": [last 50 printed lines]}`. `POST /zones/record {"key": "1|2|3|h|1r|2r|3r|w"}` (400 other keys, 409 no session or recorder still busy) writes the key and waits until the recorder prints its `> ` prompt again (5 s, 10 s for `1r 2r 3r w`) -> `{"ok": bool, "done": bool, "key", "lines": [...]}`; `ok` is false on timeout or when a line starts with `!!`.
- `/status` `zones` entries now also carry `alt` ({x,y,yaw}) when a rotated-desk pose is recorded (`panel_extras.zone_pose`).
- `png_bytes` moved to `panel_extras` (the bridge keeps the name). The bridge stops the recorder on exit.
- Tests: `tests/test_arena.py` (key / name validation, backup names, 409 rules, OccupancyGrid -> PNG with a tiny grid, recorder session against a fake script). Nothing in it touches the real robot stack.

# EE405 Team 5 — Final Demo (shared project memory)

> **Every Claude/human session MUST, before finishing:**
> 1. update the **Team board** row(s) it touched (status + date),
> 2. add one line to the **Changelog** (newest first): `YYYY-MM-DD who: what changed / what's next`,
> 3. update `NODE_MAP.md` if any topic/service/node changed, and `VENDOR_CHANGES.md` if you changed vendor code/config or robot behaviour.
> Then `git pull --rebase && git commit && git push` (remote: github.com/Geniusexe1/EE405-UGV). Keep this file short; details go in package READMEs.

## Demo
The robot is placed in an arena with 3 zones. Each zone has one picture (1 of 9 possible) and some items: R/G/B cubes, a hole and a button. Placement is random.

The robot gets a voice command, e.g. *"Stack blue on red, then place green cube next to the horse"*. It then:
1. **listens** to the command;
2. **explores** all 3 zones (`goto` + `scan_zone`) and builds a world model;
3. **plans**: the LLM turns the command plus the world model into skill calls;
4. **executes** the plan and speaks its progress.

Skill API given to the LLM:
- `goto(zone)`
- `scan_zone()`
- `pick(cube_color)`
- `place_on(target)`, where target is `cube_<c>`, `hole`, `next_to:<pic>` or `zone_N`
- `press_button()`
- `say(text)`
- `done()`

Interfaces are defined in **[NODE_MAP.md](NODE_MAP.md)**; build against them so we can work in parallel.
Everything we changed vs stock Hiwonder behaviour (speed cap, driver fix, Nav2 values, scan-match docking, system installs) is in **[VENDOR_CHANGES.md](VENDOR_CHANGES.md)**. Add a row there for every new vendor edit or behaviour change.

## Rules / decisions
- **Online models: only Gemini Flash** (flash / flash-lite) is allowed.
  - It is used for picture/hole/button recognition (VLM) and as the fallback planner.
  - Key: env `API_KEY` (in `~/.zshrc`). **Never commit keys.**
- **Planner:** local LLM via ollama v0.40.18 (`qwen2.5:3b`, Q4, 1.95 GiB, ~15 tok/s on GPU). Requests MUST send `"options":{"num_gpu":99,"num_ctx":4096,"temperature":0}` + `"format":"json"`: with low RAM ollama otherwise puts half the layers on the CPU (260% CPU, servo services time out). `sudo systemctl stop ollama` frees ~2 GB.
  - The Jetson has 8 GB shared RAM, so 7B doesn't fit alongside Nav2 + YOLO.
- **Cubes:** existing YOLO pose model `yolo_detector/checkpoints/best.pt` (classes Blue/Green/Red_Cube).
- **Exploration is scripted**, not LLM-driven. The LLM only plans after the world model is complete.
- **Code:** new code goes in `demo_mission/` (C++ Nav2 plugins in `team5_nav_plugins/`). Don't edit vendor (Hiwonder) packages except `navigation/config`, `slam/maps`, the `# Team5` cmd_vel remap + `wheel_limiter` node in `navigation/launch/include/navigation_base.launch.py`, the `# Team5` end-stop clamp in `driver/ros_robot_controller/.../ros_robot_controller_node.py`, and `driver/controller/config/init_pose.yaml` (3 s startup move) (rebuild: `colcon build --packages-select ros_robot_controller`).

## Hardware gotchas (JetRover, Orin Nano 8 GB)
- `ROS_DOMAIN_ID=11` (set in `~/.zshrc`).
- **Servo torque is inverted:** `/ros_robot_controller/bus_servo/set_state` `enable_torque` **1 = release, 0 = lock**.
- **Arm:** servos 1–5, **gripper = servo 10**.
  - Gripper pulses: open 120, close 550.
  - Read value < 524 means a cube is held (506–514 with a cube; 530–548 closed on nothing, measured 2026-12-05).
- **The depth camera (Orbbec Dabai, `/depth_cam/*`) IS the arm camera**, on link4.
  - Its TF follows the arm: `joint_state_publisher` reads `/controller_manager/joint_states`.
  - Launching it twice → `uvc_open res-6` (device busy).
  - `slam.launch.py` and `navigation.launch.py` already start it through `slam/launch/include/robot.launch.py`, which also starts the controller, the lidar and `init_pose`.
- **Odometry is open-loop**: `odom_publisher_node` integrates *commanded* cmd_vel (no encoders). Speed/accel limits above what the motors can do → odom drifts. Measured: linear ceiling 0.54 m/s per wheel (x and y equal; diagonal only ~0.38), accel ~1.2 m/s², turn ~1.1 rad/s.
- **`/cmd_vel` is capped at 0.2 m/s / 0.5 rad/s by the driver** (it's the app topic). Nav2 now goes through `wheel_limiter` → `/controller/cmd_vel` (uncapped). IMU is mounted upside down (TF handles it; raw gyro z is negated).
- **Camera TF checked 2026-12-04 in the `nav` pose:** camera points land within 3 cm of map walls, wall looks vertical (tilt ≤3°). The VLM agent's 7.7° was likely measured while the wrist was hand-posed (TF follows COMMANDED joints). Forward/look poses not re-checked yet.
- **Desks are 16.5 cm high, 20×31 cm; the lidar (15.7 cm) scans UNDER them.** Docking aligns to the walls behind, not the desk. Arm reach at desk height ≈ 0.38 m from robot centre (straight down to ~0.30 m).
- **Lidar sees only the front ~210°** (rear ±105°..180° blocked by the arm column; vendor filter blanks rear 184° of `/scan`). Rear obstacles need the camera (arm `nav` pose).
- **Lidar:** mounted 180° (front = scan angle π), range_min 0.15 m → **blind within ~7.5 cm of the front of the body** (~2.5 cm at the sides). Close-range checks need the depth camera. `/scan`. The base is omni (AMCL `OmniMotionModel`, MPPI controller).
- **After building a NEW package, open a new terminal** (or `source ~/ros2_ws/install/setup.zsh`). Otherwise navigation can't find `team5_nav_plugins` and MPPI segfaults in `on_configure` (`onPluginDeletion`, "Magick: abort" is just GraphicsMagick's signal handler).
- **Servo past its end stop reads NEGATIVE** → the vendor driver crashed (uint16 assert) and took the whole servo board down. Patched (clamp + warning). Poses must keep every servo in 0..1000: `/servo_controller` clamps commands to that range.
- **Arm accuracy: run `demo_mission/scripts/arm_calib.py` at the desk (→ `config/arm_calib.yaml`, used by all skills). Without it the fallback is `reach_dr` −0.020 m radial. Place releases 4 mm above the support.**
- **Arm default pose = vendor startup 500/765/15/220/500** (skills_impl and skill_server share it). One skill at a time; `/skill/stop` never moves the arm (a move already sent finishes).
- **Audio:** the robot has NO mic (commands come from the user's PC via `pc_mic_client.py` → asr_node HTTP). Default sink = APE analog, probably silent; HDMI sink exists. Robot IP changes with DHCP: check `hostname -I` (USB link 192.168.55.1).
- Don't `pkill -f <pattern>` broadly (it has killed shells before); kill by PID.
- Disk: cleaned on 2026-12-01 to 9.3 GB free; check `df -h` before installing models.
  - Removed: Open3D source/build, OpenCV build dir, ccache, pip cache, torch wheel.
  - About 230 MB of root-owned files in `~/third_party_ros2/Open3D` needs `sudo rm`.
  - The Open3D `LD_PRELOAD` in `~/ros2_ws/.robotrc` is commented out (backup: `.robotrc.bak`). Its stderr warning made every `xacro` launch fail.

## How to run (each line in its own terminal; `source ~/ros2_ws/install/setup.zsh`)
**Mapping (once per arena):**
```
ros2 launch slam slam.launch.py                      # drive around with the app/joystick
ros2 run nav2_map_server map_saver_cli -f ~/ros2_ws/src/slam/maps/arena --ros-args -p map_subscribe_transient_local:=true
```
**Record zone poses (once per arena):**
```
ros2 launch navigation navigation.launch.py map:=arena    # give a 2D Pose Estimate in RViz
ros2 launch navigation rviz_navigation.launch.py          # NOT slam's rviz: its /map is Volatile, so the map_server map never shows
ros2 run demo_mission zone_recorder                       # drive to each zone's viewing pose, type 1/2/3/h, HOLD STILL ~1 s (saves reference scan for mm docking)
```
**Demo stack:**
```
ros2 launch navigation navigation.launch.py map:=arena   # also starts controller, lidar, DEPTH CAMERA, init arm pose
ros2 launch yolo_detector pose_estimation.launch.py      # do NOT also launch peripherals depth_camera (device busy)
~/ros2_ws/src/demo_mission/scripts/start_ollama.sh --warm   # planner LLM (systemd `ollama`, :11434); model loads on demand, unloads after 2 min idle
ros2 launch demo_mission mission.launch.py asr:=true    # whole demo layer (skill_server, world model, VLM, planner, TTS, ASR, mission_manager)
# on YOUR PC (the robot has no mic):  pip install sounddevice numpy requests
#   python3 pc_mic_client.py --robot <robot IP from `hostname -I`> --play-tts     (Enter = talk, Enter = send; plays the robot's speech)
ros2 service call /skill/goto interfaces/srv/SetString "{data: zone_1}"         # test a skill
ros2 topic pub --once /mission/command std_msgs/String "{data: 'stack blue on red'}"
```
**Simulation (no robot needed; ALWAYS on ROS_DOMAIN_ID=50, launch files refuse 11):**
```
export ROS_DOMAIN_ID=50
ros2 launch team5_sim sim.launch.py seed:=3              # sim robot (base, lidar, arm, camera, physics) + real Nav2 on the arena map
ros2 launch team5_sim sim_mission.launch.py              # real demo layer: skill_server (sim ICP scans), world model, VLM (Gemini), planner, tts, mission_manager
ros2 topic pub --once /mission/command std_msgs/String "{data: 'stack all cubes red then blue then green'}"
ros2 run team5_sim sim_state                             # ground truth: cubes, stacks, hole, button, collisions, localisation error
ros2 service call /sim/reset interfaces/srv/SetString "{data: '{\"seed\": 7, \"robot\": true}'}"   # new arena; then re-send /initialpose (0,0,0)
```
**Old RL grasp (single taped spot):**
```
ros2 launch ros_robot_controller ros_robot_controller.launch.py
cd manipulation_experiment && python3 run_iql.py
```

## Repo layout (git repo = `~/ros2_ws/src`, whitelist `.gitignore`)
| Path | What |
|---|---|
| `demo_mission/` | **final demo package**: skill_server, mission_manager, world_model_node, vlm_detector, llm_planner, tts_node, zone_recorder; `config/arena_zones.yaml` |
| `team5_sim/` | Python simulator (no Gazebo): base/odom/lidar/arm/camera/physics + `sim_state`, `/sim/reset`; see its README |
| `team5_nav_plugins/` | C++ MPPI critic `AxisAlignCritic` (line up nearest robot axis with path; built with `XTENSOR_USE_XSIMD` to match Humble MPPI) |
| `yolo_detector/` | YOLOv8-pose cube detector → `/yolo_detector/cube_pose` (bare Pose, camera frame, first detection only, no colour) |
| `manipulation_experiment/` | own IK/FK (`manipulation/kinematics.py`), ArUco+IK grasper (`manipulation/grasping.py`), IQL RL (`run_iql.py`); not a colcon pkg, run scripts directly |
| `LLM_Planning/` | Gemini planner lab: reusable `parse_action_list` / `validate_plan` / retry loop |
| `navigation/config/` | tuned Nav2 params (vendor package, our edits) |
| `slam/maps/` | saved maps (`arena.*` for the demo) |

## Team board
| Area | Owner | Status | Next step | Updated |
|---|---|---|---|---|
| Repo, CLAUDE.md, NODE_MAP, demo_mission skeleton | Member A | ✅ done | keep up to date | 2026-12-01 |
| Arena map (`slam/maps/arena`) | Member A | ✅ done (2.5×3.9 m) | remap if arena changes | 2026-12-01 |
| Zone waypoints (`zone_recorder` → `arena_zones.yaml`) | Member A | ✅ recorded (home, zone_1..3) | re-record if arena changes | 2026-12-02 |
| `goto(zone)` skill (Nav2 NavigateToPose) | Member A | ✅ Nav2 → staging → AMCL dock → scan-match fine dock (~5 mm, squares to the WALL: lidar 15.7 cm passes under the 16.5 cm desks) → AMCL re-anchored to the zone pose | ⚠️ **MUST re-record all zones in BOTH desk layouts (zone_recorder 1/2/3 and 1r/2r/3r, AMCL checked against walls first) once the arena is final, before demo day**; desks moved since 12-02 | 2026-12-04 |
| Footprint + MPPI tuning | Member A | 🟡 32×25 cm footprint; local costmap = saved map + lidar + camera voxels, inflation 0.18/20 (2.5 cm cells); global 0.18/15; MPPI CostCritic weight 1.5, critical 20; AxisAlignCritic prefers forward (lidar leading). Tight (~35 cm) gaps still NOT passable; gap mode tried + reverted | find a gap approach that works | 2026-12-04 |
| Camera + lidar costmap | Member A | ✅ camera (arm `nav` pose, backward) in local costmap: slit −3..+6°, map-wall filter, separate clearing cloud, ON 3.5 s after arm settles; global = map + lidar | — | 2026-12-04 |
| `vlm_detector` (Gemini Flash → box → depth → map) | Member B (+agent) | 🟡 done; `gemini-3.5-flash-lite` 12/12 labels on synthetic scenes, ~2.3 s; NOT tested on real arena pictures; hit 429 quota once | test at real look poses, tune prompt/min_conf | 2026-12-02 |
| `world_model_node` | Member B (+agent) | ✅ merge, picture votes, remove; placed cubes keep z (stacks), `in_hole` flag | — | 2026-12-04 |
| YOLO: publish colour + all cubes with header | Member B (+agent) | 🟡 `/yolo_detector/cubes` (JSON, camera frame, HSV colour override) in source; install NOT rebuilt; no real cubes tested | `colcon build --packages-select yolo_detector`, test blue cube | 2026-12-02 |
| Skills `scan_zone` / `pick` / `place_on` / `press_button` | Member B (+agent) | 🟡 wired into skill_server + `/skill/stop` + `/skill/arm_default`; 3-cube towers (level from world z), refusals; dry-run (domain 77) passes at floor and 0.10 m tables; NOT on hardware | hardware test plan (in agent report / changelog), measure table height; build towers at x ≈ 0.22–0.30 m | 2026-12-04 |
| `llm_planner` (Gemini Flash first, ollama qwen2.5:3b fallback) | Member C (+agent) | ✅ stacks (bottom-first parsing, stack-aware validator), signature cleanup, num_gpu 99 / keep_alive 2m / no warmup; Gemini 0.7–9 s all correct; qwen warm 6–9 s, needs repair; 23/23 tests | check qwen on stack commands when machine is quiet | 2026-12-04 |
| ASR (whisper.cpp base.en local) | Member C (+agent) | ✅ whisper.cpp v1.9.6 CUDA; base.en GPU WER 0.007, ~0.5 s/clip; HTTP :8765/transcribe + `scripts/pc_mic_client.py` (robot has NO mic); silence gate, word fixes | real-voice test from the PC | 2026-12-04 |
| Simulator (`team5_sim`) | Member A (+agent) | ✅ full missions run end to end (Nav2, skills, VLM, planner); sim found 9 bugs, fixed | keep in sync with hardware findings (table height!) | 2026-12-04 |
| `tts_node` (piper) | Member C (+agent) | ✅ piper 1.2.0 + en_US-lessac-medium, queued, ~0.3 s synth, `/tts/done` per utterance; GET :8766/tts/latest for the PC client | check if robot speaker/HDMI makes sound, else `--play-tts` on PC | 2026-12-04 |
| `mission_manager` state machine | Member C (+agent) | ✅ tts queue, /skill/stop on cancel/timeout, /mission/start (+asr), mission.launch.py with whole demo layer; mock e2e passes incl. 4 stack phrasings | real-robot run | 2026-12-04 |

Legend: ✅ done · 🟡 partial/untested · ⬜ stub exists · ⏳ not started · ❌ blocked

## Changelog (newest first)
- 2026-12-08 A(+Claude): qwen exam after the parser: 26/26 (18 first LLM call, 6 rescued by the rules after 3 failed qwen tries, 37–64 s those). Hardware run (Gemini first): plan OK incl. auto-unstack repair, button filter OK, return home OK, but pick(red) at zone_3 MISSED twice (gripper 537/539, cause unknown: the miss message had no details). → pick now makes 2 grasp tries inside one call: a miss → new close-up → aims at the cube position from the COLOUR BLOB (`_cv_top_center`, no YOLO; ≤4 mm on synthetic images) instead of YOLO's; every close-up logs `[pos] yolo vs image`, a miss reports what it aimed at. User rule: at most ONE cube per desk at the start → exploration scans (`scan_zone explore`) keep only the best-supported cube. Exploration rescans a zone (≤2×) when the wide VLM look failed (Gemini 503/timeouts today made scans 55–70 s and can lose the picture). NOT on hardware yet.
- 2026-12-08 A(+Claude): qwen exam on the GPU: 19/26 (18 first call, 8–17 s); 4 unsolved in 6 tries (3-tower order, swap, "stack IT on red"), 3 WRONG plans accepted ("put blue on top", "all cubes in the hole", "put it on the green one"). → command parser in llm_planner (`parse_actions`: pronouns, "on top", "all", swap, press N times, pairs, take apart, go home): its actions are checked against every LLM plan (`check_actions`), and `rule_plan` writes the plan itself after the first LLM round fails (backend "rules", `rules_fallback` true). Rules alone solve 24/24 feasible exam cases. Order of trust: LLM plan must pass validator + parsed-command checks; rules only when the LLMs fail.
- 2026-12-08 A(+Claude): RESILIENCE pass (user: demo must be flawless). PLANNER: (1) rules first: a cube colour / picture / hole / button named in the command but not in the world → "there is no X" with no LLM call; (2) "infeasible"/empty plan when everything exists is rejected and retried (hardware: Gemini gave up on "stack blue on red then put red next to apple"); (3) auto-repair inserts the unstack steps before a pick of a covered cube; (4) goal checks: button pressed, cube put in the named zone / hole, swap; (5) worked examples in `demo_mission/planner_examples.py` (ADD TRICKY COMMANDS THERE; the 3 best-matching go into each prompt; every example is unit-tested); (6) 2 rounds over the backends, 2nd with the earlier errors as hints; (7) Gemini fallbacks `gemini-2.5-flash` (404) → `gemini-3.5-flash`. Exam: `scripts/plan_eval.py` (26 odd commands on 4 arenas, scored by simulated outcome): Gemini 25/26 (the miss = API 503 for 2 min; some calls 30–60 s). OLLAMA WAS CPU-ONLY SINCE THE 12-05 REBOOT (started before the GPU driver → "no usable GPU", every qwen call timed out at 90 s): restarted, systemd drop-in `10-wait-for-gpu.conf` (20 s start delay), `start_ollama.sh --warm` now checks size_vram and restarts if on CPU. MISSION: `place_on cube_<c>` now looks at the stack afterwards (`verify_stack`); "stack NOT verified" → mission_manager scans, picks the cube again, re-stacks (`place_retries` 2); robot returns to `home` after EVERY mission, also a failed one (`return_home` default true); `home` = map origin (0,0,0) = where mapping started (old home 0.841,−0.041 in git history; no reference scan → AMCL accuracy; record `h` at the real start spot for mm). Mock e2e (fail_stack_times:=1) passes. NOT on hardware yet. Hole verification waits for the hole-insertion work.
- 2026-12-08 A(+Claude): CAMERA DOCK REMOVED (user: it did not work on the robot; re-recording zone_1 fixed the "stops far" issue). Docking = Nav2 → AMCL dock → scan match to the recorded layout (normal / box). Known limit: in the box layout the lidar sees only the side walls, so forward position there relies on AMCL. zone_1 re-recorded.
- 2026-12-08 A(+Claude): phantom green in zone 3 (real green is in zone 2) replaced the real one in the world model (latest scan won) → a cube colour seen by scans in two zones keeps the better-supported one (`hits` × conf from scan_zone).
- 2026-12-08 A(+Claude): both layouts recorded for zones 1–3 (1/1r, 2/2r, 3/3r). Run: all 3 zones docked 2–3 mm from the recorded spot (normal layout), yet user: zone 1 "stopped far". Findings: zones are alcoves; in the BOX layout the rotated desk hides the back wall, the lidar sees only the two side walls → forward position NOT observable by scan match (alt refs: 45–63 points, none ahead). → CAMERA DOCK (`camera_dock`, default on): at the staging pose the depth camera (zone arm pose) finds the desk top's front edge (points at table height, `Manipulation.desk_front_edge`), robot creeps to `dock_gap` 2.5 cm before it; scan match then only fixes sideways + yaw (`lock_x`), no AMCL re-anchor in that case. Falls back to the old dock if the edge isn't seen. Synthetic test only: NOT on hardware. Button WAS seen by the VLM in zone 1 (0.97) and the 30 red detections on it were dropped; user reports "failed to detect the red button": need the launch terminal output. A green cube was reported in zone 2 AND zone 3 (one is false).
- 2026-12-08 A(+Claude): 2nd/3rd full missions. (1) Blue cube was put ON the red button: YOLO sees the button as Red_Cube and `place_on zone_N` picked the spot on it → scan drops red detections inside Gemini's button box (same look pose), free spots keep 11 cm from button/hole. (2) zone_2: desk layout changed since recording → no scan match; the lidar "wall 29 cm ahead" fallback DROVE INTO THE DESK (that desk is not 29 cm from its wall) → removed. Now TWO reference scans per zone: `zone_recorder` 1/2/3 = normal desk, 1r/2r/3r = desk rotated for the hole box (`zones[z].alt` + `<zone>_alt.npy`); fine dock picks the layout that matches. No match → stays at the AMCL dock (only creeps to something seen < 25 cm straight ahead). (3) Held cube clipped a wall (gripper is 4 cm behind the chassis in the nav pose, cube +1.5 cm) → skill_server publishes a footprint with a rear tail (`carry_tail`) to both costmaps only while holding. NONE of this tested on hardware yet. TODO: record both layouts of every zone.
- 2026-12-08 A(+Claude): FIRST FULL MISSION on hardware ("stack blue on red": explore 3 zones, Gemini plan, pick, stack) DONE ✅. zone_2 fine dock failed (desk layout changed since its reference scan: 46% inliers) → goto now falls back to a LIDAR dock instead of failing: range straight ahead = wall under the desk (docked robot front→wall 28–31 cm in all zone scans → `dock_wall_gap` 0.29) or, if < `desk_split` 0.25, the desk itself (`dock_gap` 0.02); the AMCL-only fallback stopped ~20 cm short (desk rotated since recording). Planner: a stack counts if built at ANY step ("stack blue on red then put red next to apple" failed: validator wanted the stack at the end); prompt says unstack the top cube into the current zone first. Validator test: picking a covered cube is rejected (planner must unstack first).
- 2026-12-08 A(+Claude): next_to:<pic> = that picture's zone desk. Precise hole insertion (box with an opening barely larger than a cube, needs visual alignment) DEFERRED to the last step; now testing full missions with typed commands.
- 2026-12-05 A(+Claude): see previous line (hardware session continued past midnight).
- 2026-12-04 A(+Claude): HARDWARE tests started (table 16.5 cm → `table_height` default 0.165 in mission.launch). stop ✅, goto ✅ (fine dock right, AMCL was 17° off → AMCL now re-anchored after each fine dock), arm_default ✅, scan_zone ✅ (cube within ~1 cm of tape measure). pick green MISSED: fingertips 1.2 cm beyond the cube (gripper 533) → `reach_dr` −0.012 radial correction → pick ✅ (gripper 514). World model averaged a hand-moved cube with its old spot (grasp 5 cm off, close-up saved it) → a cube seen ≥5 cm from its stored spot now replaces it. place_on zone ✅ (dropped from a few mm, cube rotated → clearance 8→4 mm); pick grabbed the far edge → reach_dr −0.020; scan_zone ignores cubes > 0.50 m (phantom blue behind the wall) and infers the zone from the pose after a skill_server restart. Retest: scan → pick → place → pick all ✅ (close-up correction 0.7–1.0 cm). vlm_detector crashed (InvalidHandle: per-request subscriptions destroyed while the executor waited) → permanent subscriptions. Stack green on red ✅ but twisted + 5–7 mm off: place_on cube_<c> now turns the held cube to the target's measured yaw. Then picks missed elsewhere on the desk (arm error depends on position) → arm calibration map: `/skill/arm_calib` + `scripts/arm_calib.py` (hover closed gripper, slide cube under, camera measures; affine + IDW map in `config/arm_calib.yaml`, replaces reach_dr). Calibration done (arm lands 2–3.6 cm further out, 12 % wider sideways, sags ~10 mm at 0.34 m → `z_sag_per_m` 0.075). Stack test bugs fixed: depth < 0.25 m ignored (garbage depth said red = level 3 → released 6 cm high), one scan cluster per colour, level k needs k−1 cubes under it, gripper held threshold 531→524 (530 miss counted as held). Stack retest: placed OK, pick of the stacked green MISSED (gripper 528) → 3-level calibration: gripper open just wider than a cube at grasp height, user puts a 1/2/3-cube stack in and jogs height (u/d/U/D), camera measures xy → 3D affine map (xyz incl. sag). 3-level calibration run (Jetson rebooted mid-run, 7 points recovered from the log; points now saved as measured, `--resume`): 13 points kept (2 level-3 outliers: camera saw lower cubes), rms 8 mm. The user's grab poses = fingertips 5–10 mm below the cube top → `grasp_height` 0.0225 = calibration z labels (must stay equal). After the reboot AMCL was still converging (no pose estimate) → scan/pick used different map poses → arm went to the wrong corner. Now scan_zone freezes map←odom until the next goto (AMCL jumps can't move arm targets) and pick/stack require the close-up to confirm the cube. Level-1 grabs held the top back corner → `grasp_offset_l1` [+1 cm fwd, −1.5 cm] (place repeats it). Cube yaw now from the top-face colour blob in the close-up image (minAreaRect → cube-top plane; synthetic ≤5°), YOLO PnP yaw as fallback; `[yaw]` log line compares both. Load average was ~19 on 6 cores: vlm_detector + skill_server decoded every camera frame in Python (~40 % each) → raw subscriptions, decoded only on demand (vlm idle 40 → 12 %). Close RViz / remote desktop when not needed (≈100 % together). Tower test: green on red good, blue on green too far forward / released high → `grasp_offset_lN` (+1 cm fwd, −1.5 cm, same for all levels) now applied to every pick AND place by the level the cube is at. Hand-moved placed cube kept its old tower z in the world model (scan said level 1, pick went 3 cm high, missed) → scan detections carry `level_checked`, world model takes their z over a placed height. Top cube landed too far forward (tower-top close-up read 1–3 cm off) → place on a tower aims at the mean of the top's close-up, its stored xy and the cubes below. Yaw = mean of image + YOLO when they agree within 15° (45° cubes: tilted gripper pinches edges; build towers close). press_button: real button 4 cm tall, 8 cm wide, ~1 mm travel → `button_height` 0.04, `press_depth` 0.004; press missed 2 cm toward the robot (wide-look depth hits the button's front face) → close-up VLM box ray onto the known top plane. Scan ignores cube clusters with conf < 0.5 (phantom green 0.36). press_button ✅ on hardware once press_depth reached 20 mm (stiff button) → default 0.022, hold 1 s. `next_to:<pic>` now = any free spot on the desk of that picture's zone (user: not literally next to it). Hole = a box on the desk (desk then rotated 90°), opening barely larger than a cube. NEXT: retest pick/stack at levels 1–3. TODO before demo: re-record zones.
- 2026-12-04 A(+Claude): SIM regression (seed 1 + seed 3, 6 missions): "stack all cubes red then blue then green" DONE twice (tower verified), "put green in the hole + press button" DONE, "stack blue on red then green next to horse" DONE, 0 collisions in the final runs. More fixes: VLM pictures limited to the 9 names (it said "bear" for the horse), planner never substitutes a picture, planner infers a cube hidden under a stack, scan_zone ignores red "cube" at the button, button top from depth, MPPI CostCritic back to 3.81/300 (gap-era values clipped a divider → localisation lost). Open: planner sometimes un-stacks and rebuilds instead of adding on top (correct but ~3x slower); table height; real-hardware test of all skills (demo_mission/HARDWARE_TEST_PLAN.md).
- 2026-12-04 A(+Claude): SIM end-to-end: "stack all cubes red then blue then green" DONE (tower verified by ground truth); "put green in the hole and press the button" DONE after fixes. Fixed (found by sim): goto while docked at the same zone / after failed undock / after skill_server restart (dock inferred from pose); Nav2 stall 3–6 cm before staging (accept after 2 s still, <10 cm); arm→zone pose switch by real distance; skill_server waits for /map; `in_hole` from place_on; tower heights from the depth image (world-model reset erased them → pick went into the tower); button top from depth inside the VLM box (VLM z ±9 mm), press 6 mm; cube orientation (`quat`) in /yolo_detector/cubes. Open: table height (skills assume floor), real YOLO detects the red BUTTON as Red_Cube (sim), qwen not re-checked on stacks.
- 2026-12-04 A(+Claude): speech done: whisper CUDA (WER 0.007, 0.5 s), piper TTS queued, PC mic client + robot HTTP endpoints. mission.launch: `asr:=true` starts asr_node for the PC mic; new `local_mic:=true` only for a mic on the robot.
- 2026-12-04 A(+Claude): skills wired into skill_server (+stop, arm state, towers, sim params); world model: one cube per colour = identity (no stacked duplicates), placed cubes keep z, `in_hole`. 11/11 world-model tests, skill dry-runs pass. Hardware test plan: run skill_server_dry_run first, then one skill at a time on the robot (see NODE_MAP + agent plan in this changelog's next entry when user is back).
- 2026-12-04 A(+Claude): user away for hours, approved all decisions that don't move the robot. Mic is on the user's PC (asr_node HTTP endpoint + `scripts/pc_mic_client.py` in progress). 4th agent building a Python simulator (`team5_sim`, ROS_DOMAIN_ID=50): sim base/lidar/arm/camera/physics + real Nav2 and demo stack. Arena facts: pictures horse/apple/cat/bicycle/cow/bird/zebra/dog/airplane (1 per zone), 3 cubes RGB, 1 red button, 1 hole (takes a whole table), items on a table per zone. OPEN QUESTION: table height.
- 2026-12-04 A(+Claude): user away; 3 agents started: (1) wire skills_impl into skill_server + /skill/stop, (2) llm_planner fixes + clean ollama benchmark + mission_manager TTS queue/stop + full mission.launch.py, (3) finish whisper.cpp + piper TTS. No robot motion without the user.
- 2026-12-04 A(+Claude): REVERTED gap mode/assist (wheel_limiter back to wheel limit + goal approach) and narrow-gap critic mode (narrow_half_width 0): made gaps worse. Kept: forward preference, map walls in local costmap, start-area map fix, 32×25 footprint, local inflation 0.18. Gap passing is still open.
- 2026-12-04 A(+Claude): robot didn't move = it started "inside" the map wall (wall behind start drawn 10 cm thick, now in the local costmap). Cleared inner wall column behind start (backup `arena.pgm.bak_pre_startfix`), removed arm notch from footprint. Next: test gap mode.
- 2026-12-04 A(+Claude): GAP MODE in wheel_limiter (measure → align → drive straight; sim: 35 cm gap, ≥4.9 cm clearance). Local costmap has the saved map (walls = GT), inflation 0.18, camera back. AxisAlign prefers forward (lidar leading). Next: test gap on robot.
- 2026-12-04 A(+Claude): local inflation 0.08 m (user), global 0.18/15, MPPI batch 700, gap test by perpendicular search (< 0.44 m). Collisions rely on MPPI footprint check + gap assist. Next: retest gap.
- 2026-12-04 A(+Claude): reverted camera-marks-at-lidar-height (not the cause). Global inflation 0.26/10 → 0.18/15 (smaller aura, hug obstacles). Next: retest gap.
- 2026-12-04 A(+Claude): gap still hit walls → wheel_limiter gap assist (lidar side clearance: slow 0.12 m/s, centre, no sliding into < 1.5 cm). Footprint 32×25 cm (measured). Next: retest gap.
- 2026-12-04 A(+Claude): tight gap: global plan went through, MPPI refused (inscribed-band penalty 300/pt). CostCritic critical_cost 300→20; local costmap 2.5 cm; camera pad 0; camera only in local costmap. Next: retest gap.
- 2026-12-04 A(+Claude): gripper caught walls going sideways through a gap → footprint includes folded-arm notch (x −0.225); AxisAlignCritic forward/backward-only when path ahead is narrow (cost ≥ 60). Next: test gaps + goto loop.
- 2026-12-04 A(+Claude): startup arm move 3 s (init_pose.yaml servo type). goto now: arm → `nav` before driving, → startup pose at staging, then dock. Next: test goto loop.
- 2026-12-04 A(+Claude): camera obstacles fixed: view slit −3..+6° (no floor), empty clouds when paused, drop points within 12 cm of map walls (lidar/map = wall truth; removed ghost walls), +80 ms stamp (measured). Global costmap now = static + inflation (40%) + ~3% live. Next: box test, then goto arm poses.
- 2026-12-04 A(+Claude): arm `nav` pose saved (`config/arm_poses.yaml`, `scripts/arm_pose.py`); camera TF verified vs map. Lidar is physically blind at the rear (cage). Both costmaps now voxel layers with lidar + `depth_obstacles` (auto-started by nav launch). Next: live test, then goto arm poses.
- 2026-12-04 A(+Claude): first commit + push. Driver crash when reading a servo past its end stop (negative position) → patched ros_robot_controller (clamp, warn), allowed vendor edit. record_arm_pose warns at end stops. Next: record nav pose.
- 2026-12-02 A(+Claude): END OF DAY handoff. 5 sub-agents ran (ollama/qwen, skills, ASR, mission+planner, VLM+world model); skills agent finished, others asked to wrap up and report. Open items for tomorrow:
  1. Arm "nav" pose: camera faces BACKWARD (upside down), set by hand; pose NOT saved (servo reads timed out under load ~30). Re-pose, `python3 demo_mission/scripts/record_arm_pose.py nav --save-only`, then command it via `/servo_controller` (TF follows COMMANDED joints only).
  2. goto: nav pose while driving, arm default at zones. Default = vendor startup pose 500/765/15/220 (init_pose.yaml 500/750/0/375 is the "horizontal" preset). Confirm.
  3. `depth_obstacles.py` → voxel layers (lidar + camera mark/clear) in BOTH costmaps; sensor_frame `depth_cam_color_optical_frame` (640x360 16UC1, fx 362).
  4. Wire `skills_impl.Manipulation` into skill_server; colcon build demo_mission (setup.py has new entry points: depth_obstacles, asr_node?).
  5. ollama: installed (systemd, GPU OK with num_gpu 99). CPU spill was RAM pressure. Clean benchmark on idle system: `python3 demo_mission/scripts/ollama_bench.py -n 2 --num-gpu 99`. qwen 3B copies signatures into `skill` and botches stacking logic → planner must sanitize + validate + Gemini fallback. Disk free 5.3 GB.
  6. Planner/mission: test with `demo_mission/scripts/mock_skills.py` on ROS_DOMAIN_ID=42 (refuses 11). NODE_MAP additions pending: `/mission/state`, `/mission/cancel`, planner `robot_zone`/error fields, `/yolo_detector/cubes`, `/world_model/remove`, `/skill/stop`.
  7. Verify camera TF pitch (see gotchas), rebuild yolo_detector, real-arena VLM test. Use ROS_DOMAIN_ID 87+ for tests (42 used by mock).
  8. ✅ 2026-12-04: first commit; remote `origin` = github.com/Geniusexe1/EE405-UGV (commits as the user's account, no Claude co-author trailer).
- 2026-12-02 A(+Claude): goto confirmed working on robot (no more bumping). Next for A: commit repo; camera+lidar costmap.
- 2026-12-02 A(+Claude): zones re-recorded with ref scans; fine dock works but bumped items at the end. Coarse (AMCL) dock now stops `coarse_standoff` 4 cm short; fine-dock pulses ≤ min(error, 2 cm) at 0.04 m/s (stall boost ≤2× keeps distance). Next: test.
- 2026-12-02 A(+Claude): zones ended 1 mm–4 cm off = AMCL error (at record + at replay). Added scan-matching fine dock: zone_recorder saves `config/zone_scans/<zone>.npy`, skill_server ICPs live scan vs ref and nudges to <5 mm / 0.6°. Next: re-record all zones, test.
- 2026-12-02 A(+Claude): dock stopped ~3 cm early (tolerance 3 cm, approaching from behind) → dock tolerance 1 cm, min creep 0.05 m/s. Found lidar blind < 7.5 cm in front. Next: test; if still short, measure low-speed tracking or dock with depth camera.
- 2026-12-02 A(+Claude): zone poses are 0–4 cm from zone items, so Nav2 never reached them. `goto` is now two-stage (staging pose from static map, ≥10 cm body clearance → straight-line dock in skill_server with footprint+1 cm lidar check; undock first on next goto). Inflation +5 cm (local 0.28, global 0.32). Next: test.
- 2026-12-02 A(+Claude): nav crash on launch = stale terminal env without `team5_nav_plugins` (core dump: plugin never loaded). AxisAlignCritic verified loading in a container. Fix: new terminal.
- 2026-12-02 A(+Claude): new pkg `team5_nav_plugins` (MPPI `AxisAlignCritic`, replaces PathAngleCritic). Goal checker xy 0.03 (stateful), progress checker 5 cm/10 s. `wheel_limiter` caps 0.08 m/s within 10 cm of `/plan` end with a 1 m/s² braking curve. Next: restart nav, test goto loop.
- 2026-12-02 A(+Claude): found Nav2 output went to `/cmd_vel` (driver caps 0.2 m/s) → rerouted velocity_smoother → new `demo_mission/wheel_limiter` (scales to wheel limit 0.52 m/s, wz 1.0) → `/controller/cmd_vel`. wz_max 1.0 (measured). Next: re-test goto loop, compare times.
- 2026-12-02 A(+Claude): measured base: 0.54 m/s ceiling, ~1.2 m/s² → MPPI vx/vy_max 0.5, a 1.2; velocity_smoother same (backups `*.bak_pre_speed`). Fixed speed_test yaw (IMU upside down). Next: yaw test → wz limit, re-test goto.
- 2026-12-01 A(+Claude): inflation +2 cm (local 0.23, global 0.27). Added `demo_mission/scripts/speed_test.py` (lidar/IMU measure of real max vx/vy/wz) before raising Nav2 speed limits. Next: run it, set limits.
- 2026-12-01 A(+Claude): footprint = measured 33×25 cm rectangle in both costmaps; inflation back to old (local 0.21 so it covers the footprint); PreferForwardCritic off, PathAngleCritic max angle 45°, vy_std 0.3. Next: re-test goto loop.
- 2026-12-01 A(+Claude): zones recorded (home, zone_1..3). Nav tuning: global radius 0.1→0.16, inflation wider/softer (local 0.35/5, global 0.40/4); MPPI adds PathAngleCritic (forward_preference) + PreferForwardCritic, vy_std 0.2. Backups `*.bak_pre_walls`, `*.bak_pre_fwd`. Next: re-test goto loop.
- 2026-12-01 A(+Claude): saved arena map; loads in navigation. Use `rviz_navigation.launch.py` (slam rviz won't show a static map). Next: record zones.
- 2026-12-01 A(+Claude): fixed `slam.launch.py` failing at xacro (stale Open3D `LD_PRELOAD` in `~/ros2_ws/.robotrc`). Next: map the arena.
- 2026-12-01 A(+Claude): created the git repo, CLAUDE.md, NODE_MAP.md and the `demo_mission` package. `zone_recorder` and `skill_server` (`goto`) are implemented; the other nodes are stubs with fixed interfaces. Built and smoke-tested (services up, stub chain mission_manager → tts works). Disk cleaned (9.3 GB free). Repo staged, **not yet committed** (the global git identity is the vendor's; set a repo-local `git config user.name/email` first). Next: map the arena, record zones.

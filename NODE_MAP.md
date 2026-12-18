# Node map / interface contract

These interfaces are **frozen**. If you change one, update this file and tell the team in CLAUDE.md's changelog.
- Custom data is **JSON in `std_msgs/String`**, so nobody has to build new msg types.
- Every skill is an **`interfaces/srv/SetString`** service (request `data`, response `success`, `message`).

```
                   ┌──────────────┐ /mission/command (String)
 mic ─▶ asr_node ──┘              ▼
                          ┌────────────────┐  /llm_planner/plan (SetString)  ┌─────────────┐
   /tts/say (String) ◀────│ mission_manager│────────────────────────────────▶│ llm_planner │ ollama qwen2.5:3b
        │                 └────────────────┘◀── /world_model/items ─────┐   └─────────────┘ (fallback Gemini Flash)
        ▼                         │ /skill/* (SetString)                 │
    tts_node ─▶ /tts/done         ▼                                      │
                          ┌──────────────┐  /vlm/detect   ┌──────────────┐  /world_model/detections  ┌──────────────────┐
                          │ skill_server │───────────────▶│ vlm_detector │─────────────────────────▶│ world_model_node │
                          └──────────────┘                └──────────────┘                          └──────────────────┘
                            │ goto → Nav2 navigate_to_pose (config/arena_zones.yaml)                          ▲
                            │ pick/place_on/press_button → IK + /servo_controller                             │
                            │ scan_zone → arm look poses → /vlm/detect + YOLO cubes ──────────────────────────┘
   /depth_cam/rgb/image_raw ─▶ yolo_detector pose_node ─▶ /yolo_detector/cube_pose (Pose, camera frame)
   /scan + /depth_cam/depth_registered/points ─▶ Nav2 local costmap voxel_layer   (cam source: TODO)
```

## demo_mission nodes (ours)
| Node | Subscribes | Publishes | Services (server) | Calls | Owner | Status |
|---|---|---|---|---|---|---|
| `skill_server` | `/map`, `/scan`, TF, `/yolo_detector/cubes`, `/yolo_detector/cube_pose`, `/world_model/items`, `/controller_manager/joint_states` | `/controller/cmd_vel` (docking only), `/servo_controller`, `/initialpose` (AMCL re-anchor after a good fine dock), `/world_model/detections` (yolo/place cubes with z) | `/skill/goto`, `/skill/scan_zone`, `/skill/pick`, `/skill/place_on`, `/skill/press_button`, `/skill/arm_default`, `/skill/arm_calib` (SetString: `hover x y`/`measure`/`save`/`clear`/`off`/`status`, used by `scripts/arm_calib.py`), `/skill/stop` (Trigger) | action `navigate_to_pose`, `/vlm/detect`, `/world_model/remove`, `/ros_robot_controller/bus_servo/get_state` (read only) | A (goto), B (manip) | goto ✅, manip 🟡 dry-run only |
| `zone_recorder` (CLI) | `/amcl_pose`, `/scan`, TF | – | – | writes `demo_mission/config/arena_zones.yaml` + reference scans `config/zone_scans/<zone>.npy`; keys 1r/2r/3r = desk rotated for the hole box → `zones[zone].alt` + `<zone>_alt.npy` (fine dock picks the matching layout) | A | 🟡 |
| `mission_manager` | `/mission/command`, `/world_model/items` | `/tts/say` | – | `/skill/*`, `/llm_planner/plan`, `/world_model/reset` | C | ⬜ |
| `world_model_node` | `/world_model/detections` | `/world_model/items` (latched) | `/world_model/reset` (Trigger) | – | B | ⬜ |
| `vlm_detector` | `/depth_cam/rgb/image_raw`, `/depth_cam/depth/image_raw`, TF | `/world_model/detections` | `/vlm/detect` | Gemini Flash | B | ⬜ |
| `llm_planner` | – | – | `/llm_planner/plan` | ollama HTTP (params `ollama_model`, `ollama_prompt_style` full/compact) / Gemini Flash | C | ⬜ |
| `tts_node` | `/tts/say` | `/tts/done` (Bool, once per utterance, queued) | – | piper; HTTP GET :8766/tts/latest?after=N&wait=S (WAV for the PC client) | C | ✅ |
| `wheel_limiter` (started by `navigation.launch.py`) | `/cmd_vel_nav_smoothed` (velocity_smoother out), `/plan`, TF | `/controller/cmd_vel` | – | – | A | 🟡 |
| `asr_node` | USB mic (optional), HTTP POST :8765/transcribe (WAV from `scripts/pc_mic_client.py`), `/tts/say` + `/tts/done` (mute while speaking) | `/mission/command`, `/asr/text`, `/asr/result` (JSON) | `/asr/listen` (Trigger, local mic only) | whisper.cpp server (base.en GPU), Gemini Flash fallback | C | ✅ |

## Message formats
**Skill args** (`/skill/<name>` `data`):
- `goto`: `zone_1|zone_2|zone_3|home`
- `pick`: `red|green|blue`
- `place_on`: `cube_<color>|hole|next_to:<picture>|zone_N`
- `scan_zone`, `press_button`: `""`

**`/world_model/detections`**, a JSON list:
```json
[{"label": "cube_red", "zone": "zone_1", "x": 1.2, "y": 0.4, "z": 0.015, "conf": 0.9, "source": "yolo"}]
```
- `label`: `cube_red|cube_green|cube_blue|hole|button|pic_<name>` (e.g. `pic_horse`)
- `x, y, z`: map frame, metres.

**`/world_model/items`**:
```json
{"items": [<detections>], "zones": {"zone_1": {"picture": "horse"}}}
```

**`/llm_planner/plan`**:
- request `data`: `{"command": "...", "world": <items JSON>}`
- response `message`:
```json
{"plan": [{"skill": "goto", "arg": "zone_2"}, {"skill": "pick", "arg": "red"}], "say": "..."}
```

## Existing nodes we use (vendor or earlier labs)
| Node / launch | Key interfaces |
|---|---|
| `navigation navigation.launch.py map:=arena` | Nav2 action `navigate_to_pose`, `/amcl_pose`, `/scan`, `/map`. Velocity chain: MPPI → `/cmd_vel_nav` → velocity_smoother → `/cmd_vel_nav_smoothed` → `wheel_limiter` → `/controller/cmd_vel` (`/cmd_vel` is the app topic, capped 0.2 m/s). **Also starts** controller, lidar, depth camera, `init_pose` |
| `slam slam.launch.py` | slam_toolbox mapping. Save with `map_saver_cli -f ~/ros2_ws/src/slam/maps/arena` |
| depth camera (Orbbec Dabai, on arm link4) | `/depth_cam/rgb/image_raw`, `/depth_cam/depth/image_raw`, `/depth_cam/depth_registered/points` |
| `yolo_detector pose_estimation.launch.py` | `/yolo_detector/cube_pose` (Pose, camera optical frame, first cube only, no colour), `/yolo_detector/pose_image` |
| servo controller | `/servo_controller` (`servo_controller_msgs/ServosPosition`), `/controller_manager/joint_states`, `/ros_robot_controller/bus_servo/{get_state,set_state}` |
| vendor IK | `/kinematics/set_pose_target` (`kinematics_msgs/SetRobotPose`) |
| own IK/FK | `manipulation_experiment/manipulation/kinematics.py` (python, no ROS) |

## Additions 2026-12-04 (planner / mission / world model)
**mission_manager**
- `/mission/command` (String): start a mission with this command (as before).
- `/mission/start` (std_srvs/Trigger): with `use_asr:=true` says "I am listening", calls `/asr/listen`, runs the heard command (reply = text); otherwise runs param `default_command`.
- `/mission/cancel` (std_srvs/Trigger): cancels; calls `<skill_prefix>/stop` and waits up to `stop_grace_s`.
- `/mission/state` (String JSON, latched): `{state: IDLE|LISTENING|EXPLORING|PLANNING|EXECUTING|DONE|FAILED|CANCELLED, command, step, n_steps, current, plan, detail, robot_zone, t}`.
- Speech: one `/tts/say` at a time, waits for `/tts/done` (std_msgs/Bool) up to the estimated duration + 4 s.
- Params: `skill_prefix` (/skill), `use_asr`, `asr_timeout`, `asr_attempts`, `default_command`, `tts_timeout_s`, `stop_grace_s`, `dry_run`, `skip_explore`, `return_home`, per-skill `timeout_<skill>`.

**`/skill/stop`** (std_srvs/Trigger, skill_server): cancels the Nav2 goal, stops docking loops and manipulation at their next step (a servo move already sent finishes; stop never moves the arm), zeroes `/controller/cmd_vel`. **One skill at a time**: a second call waits `skill_wait_s` (10 s) then returns `busy`. skill_server params: `zones_file`, `scans_dir`, `arm_poses_file`, `table_height` (0 = items on the floor; real desks 0.165, default in mission.launch), `reach_dr` (radial arm reach correction, default −0.020 m, ignored when `arm_calib_file` exists), `arm_calib_file` (`config/arm_calib.yaml`), `reanchor_amcl` (true), `manip_dry_run`, `skill_wait_s`.

**`/llm_planner/plan`**
- request may add `"robot_zone"`.
- reply adds `backend`, `attempts`, `notes`, `latency_s`; on failure `success=false` + `{"plan":[],"say":..., "error":"infeasible"|...}`.
- params: `backends` (default `[gemini, ollama]`), `gemini_fallback_models`, `warmup` (false).
- stacks: first colour named = bottom ("stack all cubes red then blue then green"); "X on Y on Z" = Z bottom.

**World model items** (`/world_model/items`) extra fields: `id`, `n`, `stamp`, `placed` (true once our own `place_on` put it there: its z is then kept, YOLO only nudges x/y), `in_hole` (cube placed within 6 cm of the hole, or flagged by the skill). Detections may also carry `box_2d`, `cam`, `depth_src` (VLM); `x/y/z` may be `null`. `/world_model/remove` (SetString): `zone_N` | `cube_red` | `zone_N:cube_red` | `id:N`.

**YOLO**: `/yolo_detector/cubes` (String JSON list `[{color, conf, x, y, z, u, v, yolo_color, frame, stamp}]`, camera optical frame, all cubes, `[]` when none). `/yolo_detector/cube_pose` unchanged.

## Simulator (team5_sim, ROS_DOMAIN_ID=50 only)
`sim_robot` replaces the hardware bring-up and serves the same interfaces as the robot: subscribes `/controller/cmd_vel`, `/cmd_vel` (capped), `/servo_controller`; publishes `/odom` + TF, `/scan_raw` (→ vendor filter → `/scan`), `/controller_manager/joint_states`, `/depth_cam/{rgb,depth}/image_raw` + camera_info, optional ground-truth `/yolo_detector/cubes` (`gt_cubes:=true`, default); serves `/ros_robot_controller/bus_servo/get_state`. Sim-only: `/sim/state` (String JSON ground truth), `/sim/reset` (SetString JSON `{seed, robot, table_height}`). `sim_skill_server` = the real SkillServer with `scans_dir` = `team5_sim/config/zone_scans_sim`.

**skill_server additions (2026-12-08):** `/skill/scan_zone` with data `"explore"` = first look at a zone, keeps at most one cube (the arena starts with ≤1 cube per desk). `skill_server` publishes `geometry_msgs/Polygon` on `/local_costmap/footprint` and `/global_costmap/footprint` (rear tail while a cube is held). `llm_planner` result has `backend` = `gemini` | `ollama` | `rules`.

`/vlm/detect` data `"<zone> pictures"` (2026-12-08) = only the zone picture is wanted (used at the scan look `high`); Gemini first, the stock COCO YOLO on the robot if every Gemini model fails. skill_server params `wrist_sign` (1.0), `wrist_offset_deg` (0.0).

**2026-12-10 additions.** `skill_server` params / `mission.launch.py` args: `grasp_fwd` (0.0 m), `grasp_down` (0.015 m), `hole_precise` (true). `skill_server.zone_layout[zone]` = `normal` | `box` (from the lidar back wall at the fine dock); in the box layout `scan_zone` publishes a `hole` detection (`source: layout`) from the box geometry. `asr_node` HTTP reply has `command` (the text sent to `/mission/command`). Tools: `demo_mission/scripts/arm_check.py`, `wrist_test.py`, `collect_cube_frames.py`, `asr_selftest.py`; `yolo_detector/tools/{eval_arena,make_synthetic_arena,train_cubes,autolabel_frames}.py`.

**2026-12-11 additions.** `scripts/panel_bridge.py` (node `panel_bridge`, not in a launch file): HTTP :8770 for the PC control panel; subscribes `/mission/state`, `/world_model/items`, `/tts/say`, `/asr/text`, `/rosout`, `/amcl_pose`, `/ros_robot_controller/battery`, `/depth_cam/rgb/image_raw` (only while pictures are requested); publishes `/mission/command`, `/initialpose`, `/controller/cmd_vel` (zeros on STOP); calls `/mission/cancel`, `/skill/stop`, `/skill/*`; starts/stops the navigation, cube-detector and mission launches as its own child processes. See `demo_mission/PC_PANEL_GUIDE.md`. `skill_server` params: `j3_offset_deg` (3.7), `cam_fix`, `arm_calib_file`; `llm_planner` default model `team5-planner`, `ollama_prompt_style` compact. `place_on` also accepts `hole direct` and `hole unwedge <colour>`.

`skill_server` 2026-12-11: params `hole_dock` (true), `hole_dock_x` (0.28 m), `hole_dock_tol` (0.012), `hole_dock_rounds` (5): camera dock on the box opening at the end of `goto` when the back wall is hidden.

**Quick exploration (2026-12-11, NOT run on the robot yet):** `/skill/goto` data `"<zone> view"` = Nav2 to a spot about `view_dist` (0.30 m, wherever the map has room) straight back from the zone pose, arm to the `view` pose (`view_arm_pulses`, camera 13° below horizontal), no docking. `/skill/scan_zone` data `"glance <zone>"` = one picture now, read by Gemini in the background (returns at once); `"glance_wait"` = wait for all pictures, message = JSON `{zone: {ok, labels, picture, model, s}}`. `/vlm/detect` data `"<zone> glance"` / `"glance_wait"` do the same on the VLM side; glance detections go to `/world_model/detections` with `source: "glance"`, **no position** (`x/y/z` null) and may include `cube_<colour>`. `mission_manager` param `quick_explore` (true; launch arg) uses them; a zone gets its close `scan_zone` the first time the plan works there.

**2026-12-11 (later, NOT run on the robot):** `/skill/scan_zone` data `"quick"` (also `"explore quick"`) = rest pose (box check) + looks `far` and `near`, Gemini once at `near`, no wall-picture look; `mission_manager` uses it for every scan during a task. `/skill/scan_zone` data `"gap"` = the gap look only, no driving: message = gap robot front → box front, frames in `~/vlm_debug/gap/`. `goto` at a desk with the hole box: camera dock on the opening, then `gap_dock` (skill_server params `gap_dock` true, `box_gap` 0.015, `box_gap_tol` 0.004, `gap_max_travel` 0.08; Manipulation `front_edge_x` 0.16, `front_edge_z` 0.10).

**2026-12-12 (NOT run on the robot):** `/skill/goto "<zone> view"` may stop with the REAR towards the zone (driving pose, camera looks out of the back) when that saves more than 60° of turning (`skill_server` param `view_rear`, true; `"<zone> view front"` forces the front camera); `/vlm/detect "<zone> glance rot180"` turns that upside-down picture. Box desk: forward moves of the camera dock are measured on the depth camera's distance to the wall behind the desk (`skill_server.wall_drive`, `Manipulation.wall_range`). No lidar scans → `skill_server.lidar_unstick` backs off ~8 mm and waits for the lidar to spin up.

**2026-12-12 (later, NOT run on the robot):** box desk approach in `goto` = square on the wall (depth) → centre on the opening → drive until the wall is `box_wall_to_edge` (0.33 = desk 0.31 + 0.02) + `box_gap` ahead of the robot's front → gap look at the DESK's front edge (`desk_skirt_z` 0.08). `/skill/scan_zone "detail"` = rest pose + `far`, `near`, `near_left`, `near_right`, one Gemini call (used after a missed grab).

**2026-12-12 (run 6 fixes, NOT run on the robot):** `/skill/scan_zone "wall"` = read the wall distance with the level camera (no driving); `"wall_record"` = save that reading as the stop distance for rotated desks (`config/box_wall.yaml`; until then `box_wall_ref` 0.45). At a zone where a hole is known `goto` stops `box_standoff` 0.10 m short of the recorded pose, skips the laser match and drives on the wall depth. `gap_dock` default false. `view_rear` default true again.

**2026-12-12 box desk, SIMPLIFIED (replaces the camera dock on the opening, the gap look and the wall-rule notes above; NOT run on the robot):** at a zone with a known hole `goto` = Nav2 to the staging pose with the arm level at the wall (`wall_look_pulses`) → lidar line fit of the desk front (`desk_line`): turn until parallel (< 1.5°) → drive in on the level camera's wall depth (`wall_drive`) until it reads the value recorded for the rotated desk (`zones[zone].alt.wall`, written by `zone_recorder` 1r/2r/3r through `/skill/scan_zone "wall_record"`), or, with nothing recorded, until the lidar's gap minus `box_gap` (0.02) has been driven. Removed: `hole_dock`, `gap_dock`, `scan_zone "gap"` / `"wall"`, `box_wall.yaml`.

**2026-12-17:** scan look `front` (desk strip right before the robot) added to `scan_zone` (all modes; not over the hole box).

**2026-12-17:** `skill_server` is also an action client of `compute_path_to_pose` (route direction for `squeeze`).

**2026-12-17 obstacle memory:** `skill_server` publishes `/obstacle_memory/points` (sensor_msgs/PointCloud2, frame `map`, 2 Hz, only while an obstacle is remembered); both costmaps mark it (voxel layer source `memory`). `skill_server` subscribes `/plan` (nav_msgs/Path).

**Obstacle mode (2026-12-17):** `skill_server` parameter `obstacle_mode` (bool, live-settable): true = line-up (gate) + squeeze / crawl at narrow openings, false = Nav2 by itself; the obstacle memory is on in both. Panel bridge: `POST /mode {"obstacle": bool}`, field `obstacle_mode` in `GET /status`; saved in `~/panel_logs/obstacle_mode`, read by `mission.launch.py` (arg `obstacle_mode`).

**Reach fallback (2026-12-18):** `skill_server` params `reach_nudge` (true), `reach_want` 0.29, `reach_far` 0.33, `reach_max` 0.37, `reach_step` 0.12 (m): before pick / place_on cube / press_button the robot creeps forward when the scanned item is too far ahead (no new topics or services).

**Speech persona (2026-12-18):** `tts_node` param `persona` (plain | yo | jamaican | pirate | sassy), launch arg `tts_persona`; rewords the text of `/tts/say` before synthesis (no new topics).

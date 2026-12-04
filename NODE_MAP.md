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
| `skill_server` | `/map`, `/scan`, TF | `/controller/cmd_vel` (only while docking/undocking) | `/skill/goto`, `/skill/scan_zone`, `/skill/pick`, `/skill/place_on`, `/skill/press_button` | action `navigate_to_pose`, `/vlm/detect` | A (goto), B (rest) | goto 🟡, rest ⬜ |
| `zone_recorder` (CLI) | `/amcl_pose`, `/scan`, TF | – | – | writes `demo_mission/config/arena_zones.yaml` + reference scans `config/zone_scans/<zone>.npy` | A | 🟡 |
| `mission_manager` | `/mission/command`, `/world_model/items` | `/tts/say` | – | `/skill/*`, `/llm_planner/plan`, `/world_model/reset` | C | ⬜ |
| `world_model_node` | `/world_model/detections` | `/world_model/items` (latched) | `/world_model/reset` (Trigger) | – | B | ⬜ |
| `vlm_detector` | `/depth_cam/rgb/image_raw`, `/depth_cam/depth/image_raw`, TF | `/world_model/detections` | `/vlm/detect` | Gemini Flash | B | ⬜ |
| `llm_planner` | – | – | `/llm_planner/plan` | ollama HTTP / Gemini Flash | C | ⬜ |
| `tts_node` | `/tts/say` | `/tts/done` (Bool) | – | piper | C | ⬜ |
| `wheel_limiter` (started by `navigation.launch.py`) | `/cmd_vel_nav_smoothed` (velocity_smoother out), `/plan`, TF | `/controller/cmd_vel` | – | – | A | 🟡 |
| `asr_node` (TBD) | mic | `/mission/command` | – | whisper.cpp | C | ⏳ |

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

# demo_mission

The demo layer: everything between a spoken command and a verified result. ROS 2 Humble, Python (`ament_python`).

## Nodes

| Node | Role |
|---|---|
| `mission_manager` | State machine: IDLE → LISTENING → EXPLORING → PLANNING → EXECUTING → DONE / FAILED, CANCELLED from any state; recovery and return home |
| `llm_planner` | Command + world model → checked list of skill calls (rules, fine-tuned Qwen3-4B via ollama, validator, repair, Gemini and rule fallbacks) |
| `skill_server` | The skills `goto`, `scan_zone`, `pick`, `place_on`, `press_button`, `stop`, `arm_calib`; staged docking with lidar ICP; arm safety |
| `world_model_node` | Merges detections into one object list in map coordinates (latched) |
| `vlm_detector` | Gemini Flash detections of pictures, button and hole, with a local fallback |
| `depth_obstacles` | Rear obstacle cloud from the wrist depth camera in the travel pose |
| `wheel_limiter` | Scales Nav2 commands so no mecanum wheel exceeds 0.52 m/s; slow final approach |
| `asr_node` / `tts_node` | whisper.cpp speech recognition and piper speech, both over HTTP to the laptop |
| `zone_recorder` | Records zone poses, lidar reference scans and wall readings |

Library modules: `skills_impl.py` (all manipulation), `arm.py` (kinematics, calibration, servo I/O),
`planner_examples.py`, `common.py`, `tts_persona.py`.

Interfaces (topics, services, message formats) are listed in [`../NODE_MAP.md`](../NODE_MAP.md).

## Launch

```bash
ros2 launch demo_mission mission.launch.py asr:=true
```

Useful arguments: `asr`, `local_mic`, `skill_server`, `backends` (planner order), `dry_run`, `skip_explore`,
`return_home`, `j3_offset_deg`, `arm_calib`, `tts_persona`. Navigation and the cube detector are started separately
(see the top-level README).

## Configuration (`config/`)

| File | Contents |
|---|---|
| `arena_zones.yaml` | Home and zone poses (map frame), including the rotated-desk variants and wall readings |
| `zone_scans/*.npy` | Lidar reference scans for ICP docking, one per zone and layout |
| `arm_calib.yaml` | Arm calibration: commanded vs measured points, joint-3 offset, outliers |
| `arm_poses.yaml` | Named arm poses (travel, look, rest) |
| `planner_paraphrases.json` | Command paraphrases used to generate the planner training set |

## Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `arm_calib.py`, `arm_check.py`, `recalib_camera.py`, `wrist_test.py` | Arm calibration and health checks |
| `record_looks.py`, `record_session.py`, `record_arm_pose.py` | Recorders used for diagnosis (frames, joint angles, detections, skill log) |
| `calib_camera_latency.py`, `speed_test.py` | Camera latency and base speed limits |
| `make_planner_dataset.py`, `plan_eval.py`, `plan_cli.py`, `ollama_bench.py`, `install_planner_model.sh`, `start_ollama.sh` | Planner dataset generation, exam, benchmarking and deployment |
| `asr_selftest.py`, `asr_test.py`, `asr_http_test.py`, `pc_mic_client.py` | Speech tests and the laptop microphone client |
| `panel_bridge.py`, `panel_extras.py`, `start_panel_bridge.sh` | HTTP bridge for the control panel (port 8770) |
| `mock_skills.py`, `mock_world.json`, `e2e_send.py` | Mock skills and end-to-end tests without hardware |
| `collect_cube_frames.py`, `vlm_bench.py` | Data collection and VLM benchmarking |
| `demo_revert.sh` | Switches individual subsystems back to their last hardware-tested versions |
| `wifi_auto.sh` | Joins the saved network at boot, with the vendor hotspot as fallback |

`training/planner_finetune.ipynb` is the Colab notebook used to fine-tune the planner (QLoRA).

## Tests

```bash
python3 -m pytest demo_mission/test -q            # validator, world model, arm geometry
python3 demo_mission/test/skill_server_dry_run.py # skill server against mocks (isolated ROS domain)
```

See also [`HARDWARE_TEST_PLAN.md`](HARDWARE_TEST_PLAN.md) and [`PC_PANEL_GUIDE.md`](PC_PANEL_GUIDE.md).

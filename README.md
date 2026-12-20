# EE405 Team 5: autonomous mobile manipulation with an on-board language planner

A Hiwonder JetRover (mecanum base, 5-DOF arm, wrist depth camera, 2D lidar, Jetson Orin Nano 8 GB) that takes a
spoken command, explores an arena, plans with a fine-tuned language model running on the robot, and carries the
plan out with navigation and manipulation skills that verify their own results.

KAIST EE405 Capstone Design, Fall 2026, Team 5. **Final demo: full score.**
The demonstrated state is tagged [`milestone-final-demo`](../../releases/tag/milestone-final-demo).

![Full mission on the real arena map](docs/media/mission_overview.gif)

*Full mission rendered on the robot's own arena map and zone poses: explore, plan, execute, return.*

## The task

The arena has three zones. Each zone holds one of nine pictures and some of: red, green and blue cubes, a button, and a
box with a 36 × 38 mm opening. Placement is random. The robot receives a command such as

> “Stack the cube at the cat on the cube at the apple, then press the button.”

and must:

1. **Listen:** the command is recorded on the operator's laptop and transcribed on the robot.
2. **Explore:** visit the three zones and build a world model (pictures, cubes, stacks, button, hole).
3. **Plan:** the local planner turns the command and the world model into a list of skill calls.
4. **Navigate:** drive to the zones the plan needs and dock with millimetre accuracy.
5. **Perform and verify:** pick, place, stack, press and insert, checking every step and recovering from failures.

## Highlights

| | Result |
|---|---|
| Fine-tuned Qwen3-4B planner (QLoRA, 5,000 generated plans) running on the robot | 25/26 on our planner exam, 7.6 s per plan |
| Rear obstacle sensing: the wrist depth camera faces backward while driving | +83° coverage behind a lidar that only sees the front 210° |
| Holonomic driving with a wheel-aware velocity limiter and a custom C++ MPPI critic | 0.2 → 0.5 m/s top speed |
| Zone docking by lidar scan matching (ICP) against recorded reference scans | < 5 mm and < 0.6° (from up to 4 cm and 17°) |
| Arm calibrated with its own wrist camera, 14 points at three heights | 2.4 mm mean residual |
| Joint-3 backlash measured with known-size objects and compensated | offset tracked through four re-tightenings |
| Cube detector fine-tuned on 1,462 synthetic arena views | 7/13 → 12/13 on held-out real frames |
| Images captured while driving, read by Gemini in parallel | exploration never blocks on inference |
| Every skill verifies itself; failed steps trigger rescan and re-plan | graceful abort with a spoken reason |
| Browser control panel on the laptop, 64 MB bridge on the robot | full visibility of a headless robot |

![Rear obstacle sensing](docs/media/rear_sensing.gif)

## Architecture

```
 Laptop (no ROS)                         Robot: Jetson Orin Nano, ROS 2 Humble
 ───────────────                         ────────────────────────────────────────────────────────────
 microphone ──HTTP──▶ asr_node (whisper.cpp) ──▶ mission_manager (state machine) ──▶ tts_node (piper) ──HTTP──▶ speaker
                                                   │            ▲
                                       plan request│            │ world model
                                                   ▼            │
                                        llm_planner        world_model_node ◀── vlm_detector (Gemini: pictures, button, hole)
                              (rules → Qwen3-4B → validator)        ▲
                                                   │ skill calls    └── yolo_pose_node (YOLOv8-pose cubes + colour vote)
                                                   ▼
                                        skill_server: goto · scan_zone · pick · place_on · press_button · stop · arm_calib
                                           │                         │
                                           ▼                         ▼
                        Nav2 (AMCL, MPPI + AxisAlignCritic,     arm IK + calibration map ─▶ servos
                        costmaps: map + lidar + rear depth)
                                           │
                                           ▼
                                      wheel_limiter ─▶ mecanum base
 control panel ◀──HTTP :8770──▶ panel_bridge (status, logs, camera, map, bring-up, stop, teleop)
```

Design principles:

1. Every capability is a skill behind one service interface (string in, success and a reason out), used by the
   planner, the mission manager, a terminal and the control panel alike.
2. Inter-node data is JSON in plain string messages, against a written interface contract ([NODE_MAP.md](NODE_MAP.md)).
3. The language model only proposes plans. Code validates every plan, and every skill checks its own result.

## Repository layout

| Path | Contents |
|---|---|
| [`demo_mission/`](demo_mission/) | The demo layer: skills, mission manager, planner, world model, vision, speech, docking, calibration and test scripts |
| [`team5_nav_plugins/`](team5_nav_plugins/) | C++ MPPI critic `AxisAlignCritic` for the mecanum base |
| [`team5_sim/`](team5_sim/) | Python simulator (no Gazebo) that runs the real Nav2 and mission stack |
| [`yolo_detector/`](yolo_detector/) | YOLOv8-pose cube detector, synthetic-data generator, training and evaluation tools |
| [`control_panel/`](control_panel/) | Laptop control panel (aiohttp server + web UI) and the robot bridge |
| [`navigation/`](navigation/), [`slam/`](slam/), [`driver/`](driver/) | Our edits to the vendor packages: Nav2 parameters, arena map, launch remap, driver fix |
| [`manipulation_experiment/`](manipulation_experiment/) | Earlier lab: own kinematics, ArUco grasping, IQL reinforcement learning |
| [`LLM_Planning/`](LLM_Planning/) | Earlier lab: Gemini planner with plan parsing and validation |
| [`NODE_MAP.md`](NODE_MAP.md) | Every node, topic and service, with message formats |
| [`VENDOR_CHANGES.md`](VENDOR_CHANGES.md) | Every deviation from stock JetRover behaviour, with rationale and rollback |
| [`docs/`](docs/) | Presentation notes with measurements, the full development log, media |

## Running it

The repository is `~/ros2_ws/src` on the robot. Build with `colcon build` and source `~/ros2_ws/install/setup.zsh`
in every terminal. The robot uses `ROS_DOMAIN_ID=11`. The Gemini key is read from the environment variable
`API_KEY` and is never stored in the repository.

**Demo stack** (one terminal each):

```bash
ros2 launch navigation navigation.launch.py map:=arena    # base, lidar, depth camera, Nav2
ros2 launch yolo_detector pose_estimation.launch.py       # cube detector
~/ros2_ws/src/demo_mission/scripts/start_ollama.sh --warm  # local planner model (ollama)
ros2 launch demo_mission mission.launch.py asr:=true      # skills, world model, vision, planner, speech, mission
```

Then either use the control panel (below) or send a command directly:

```bash
ros2 topic pub --once /mission/command std_msgs/String "{data: 'stack blue on red'}"
ros2 service call /skill/goto interfaces/srv/SetString "{data: zone_1}"   # a single skill
```

**Control panel** (on the laptop, no ROS needed): see [`control_panel/README.md`](control_panel/README.md).
`Robot Panel.bat` starts the laptop server, connects over SSH and starts the bridge on the robot.

**New arena** (once): map with `ros2 launch slam slam.launch.py`, save with `map_saver_cli`, then record the zone
poses and their reference scans with `ros2 run demo_mission zone_recorder` (or the panel's Arena tab).

**Simulation** (no robot): see [`team5_sim/README.md`](team5_sim/README.md). Always on `ROS_DOMAIN_ID=50`.

## Testing

- Unit tests: `demo_mission/test/` (planner validator, world model, arm geometry, hole logic) and
  `control_panel/tests/` (panel server and bridge).
- Dry runs of the skill server and the whole mission against mock skills, on isolated ROS domains.
- Simulated missions with `team5_sim`, run before every change reached the hardware.
- A written hardware test plan: [`demo_mission/HARDWARE_TEST_PLAN.md`](demo_mission/HARDWARE_TEST_PLAN.md).
- Exams: `demo_mission/scripts/plan_eval.py` (planner), `yolo_detector/tools/eval_arena.py` (detector).

## Documentation

- [`docs/PRESENTATION_NOTES.md`](docs/PRESENTATION_NOTES.md): each subsystem's problem, measurement, fix and numbers.
- [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md): the dated engineering log kept throughout the project.
- [`VENDOR_CHANGES.md`](VENDOR_CHANGES.md) and [`NODE_MAP.md`](NODE_MAP.md): platform changes and interfaces.

## License

Our code is released under the [MIT License](LICENSE). Files from Hiwonder's JetRover software (the driver node,
the Nav2 configuration and launch files we edited, the JetRover description, URDF and meshes) remain under the
vendor's terms; our edits inside those files are marked `# Team5`.

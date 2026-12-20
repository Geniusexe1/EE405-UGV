# Results

Full final demo on video: **[youtu.be/aENl6vv12Lw](https://youtu.be/aENl6vv12Lw)**.

Measured results for each subsystem, with the figures and animations used in the final presentation. Every number
comes from a script, a recording or the robot's logs; the method behind each is described in
[PRESENTATION_NOTES.md](PRESENTATION_NOTES.md). Animations are rendered from the robot's URDF in the
[3D viewer](urdf_viewer/); where geometry is illustrative rather than measured, the caption says so.

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/before_after_numbers_dark.png"><img src="media/charts/before_after_numbers_light.png" alt="Summary of measured before and after values" width="100%"></picture>

## Navigation

### Rear obstacle sensing
The lidar sees only the front 210°: the arm column blocks the rear and the vendor filter discards 184°. In the travel
pose the wrist depth camera faces backward; a −3° to +6° band of its depth image becomes an obstacle cloud fused into
the costmap with the lidar and the saved map (+83° coverage).

| Lidar only: the obstacle behind is not seen | Lidar + rear depth camera: the obstacle is marked |
|---|---|
| <img src="media/clips/scene1_before.gif" alt="Lidar only: the obstacle behind is not seen" width="100%"> | <img src="media/clips/scene1_after.gif" alt="Lidar + rear depth camera: the obstacle is marked" width="100%"> |

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/sensor_coverage_dark.png"><img src="media/charts/sensor_coverage_light.png" alt="Lidar field of view and rear camera coverage" width="100%"></picture>

### Holonomic motion and velocity limits
The driver caps `/cmd_vel` at 0.2 m/s; Nav2 now goes through `wheel_limiter`, which keeps every mecanum wheel under
0.52 m/s, and the `AxisAlignCritic` keeps a body axis on the path (0.54 m/s along an axis, 0.38 m/s diagonally).
Top speed under Nav2: 0.2 → 0.5 m/s.

| Diagonal / turn-and-drive motion | Axis-aligned holonomic motion |
|---|---|
| <img src="media/clips/scene12_before.gif" alt="Diagonal / turn-and-drive motion" width="100%"> | <img src="media/clips/scene12_after.gif" alt="Axis-aligned holonomic motion" width="100%"> |

<img src="media/figures/mecanum_limit.png" alt="Per-wheel speed demand vs direction of travel" width="100%">

### Docking by lidar scan matching
Staging pose → straight creep stopping 4 cm short → ICP against the scan recorded at the zone → AMCL re-anchored.
Error: up to 4 cm and 17° with AMCL alone → < 5 mm and < 0.6° (2–3 mm measured at all three zones). A replay study
showed ICP reporting 93–100% inliers while recovering nothing when the back wall was hidden, so ICP is only used when
the wall is visible.

<img src="media/clips/scene4_after.gif" alt="Live scan aligned to the reference scan" width="100%">

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/zone_scans_dark.png"><img src="media/charts/zone_scans_light.png" alt="Recorded lidar reference scans of the three zones and home" width="100%"></picture>

### Localisation integrity
If the initial pose arrives before AMCL is active, AMCL stays at (0, 0, 0°), inside the wall inflation, and MPPI finds no
path. `goto` now refuses to drive when the lidar does not fit the map at the AMCL pose and re-anchors from the home scan.
The map itself was corrected by hand against lidar scans.

<img src="media/figures/localisation_guard.png" alt="Default AMCL pose vs recorded home pose on the real map" width="100%">

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/map_evolution_dark.png"><img src="media/charts/map_evolution_light.png" alt="Arena map versions and the cells corrected by hand" width="100%"></picture>

### Narrow passages
Obstacle memory in both costmaps, alignment 50 cm before an opening, and a lidar-centred creep when Nav2 stops making
progress. An earlier gap mode that passed in simulation but degraded on hardware was reverted. (Gap geometry illustrative.)

| Nav2 only: angled approach fails | Align, then creep through |
|---|---|
| <img src="media/clips/scene3_before.gif" alt="Nav2 only: angled approach fails" width="100%"> | <img src="media/clips/scene3_after.gif" alt="Align, then creep through" width="100%"> |

## Manipulation

### Arm calibration with the wrist camera
The gripper hovers over a 1-, 2- or 3-cube stack and the wrist camera measures the true fingertip position. A 3D affine
model plus a damped residual map corrects every command: 2.4 mm mean / 4.0 mm max residual over 14 points.
The animation replays the real calibration points; the right panel shows an affine re-fit residual magnified 4×.

| Commanded vs measured (raw error) | Residuals after correction |
|---|---|
| <img src="media/clips/scene7_before.gif" alt="Commanded vs measured (raw error)" width="100%"> | <img src="media/clips/scene7_after.gif" alt="Residuals after correction" width="100%"> |

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/arm_calibration_dark.png"><img src="media/charts/arm_calibration_light.png" alt="Calibration error vectors and mean error, loose vs tightened elbow" width="100%"></picture>

### Joint-3 backlash
A systematic 3 cm grasp offset was traced, by imaging objects of known size from six look poses, to ~10° of play in the
elbow. The residual offset is measured after each tightening and compensated in every command and joint reading.

<img src="media/photos/rulercheck_1211_000403.jpg" alt="The same box opening seen from six look poses with the loose elbow" width="100%">

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/j3_sag_offsets_dark.png"><img src="media/charts/j3_sag_offsets_light.png" alt="Joint-3 offset after each tightening" width="100%"></picture>
| Uncompensated droop: the grasp misses | Offset compensated: the grasp succeeds |
|---|---|
| <img src="media/clips/scene5_before.gif" alt="Uncompensated droop: the grasp misses" width="100%"> | <img src="media/clips/scene5_after.gif" alt="Offset compensated: the grasp succeeds" width="100%"> |

### Wrist orientation in the inverse kinematics
The wrist sign was chosen by a test valid only for a vertical tool, so every leaning grasp was 20–32° off. A numeric
solution brings it to ≤ 0.01° over 1,620 test poses.

| Sign error: jaws 26° off the cube | Numeric solution: jaws square to the faces |
|---|---|
| <img src="media/clips/scene11_before.gif" alt="Sign error: jaws 26° off the cube" width="100%"> | <img src="media/clips/scene11_after.gif" alt="Numeric solution: jaws square to the faces" width="100%"> |

### Insertion into a 36 mm opening
At full reach the tool leans 30–40°; a 30 mm cube tilted 30° spans 41 mm and wedges. The cube is now staged beside the
opening, the offset measured in one image, the forward axis lined up first, and the cube lowered 10–18 mm into the
opening with a single tool lean before release. (Lean angles in the animation illustrative.)

| Tilted tool: the cube wedges | Level, lowered, then released |
|---|---|
| <img src="media/clips/scene6_before.gif" alt="Tilted tool: the cube wedges" width="100%"> | <img src="media/clips/scene6_after.gif" alt="Level, lowered, then released" width="100%"> |

<img src="media/photos/hole_staged.jpg" alt="Wrist camera: cube staged beside the opening" width="60%">

## Perception

YOLOv8s-pose finds cubes with four top-face keypoints; a pixel colour vote overrides the class; Gemini Flash reads
pictures, the button and the hole. The cube detector was fine-tuned on 1,462 synthetic arena views rendered with the
robot's camera geometry: 7/13 → 12/13 correct on held-out real frames, button false positives 3 → 0.

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/yolo_training_dark.png"><img src="media/charts/yolo_training_light.png" alt="Detector training curves and real-frame exam" width="100%"></picture>

| Held-out real frames | Gemini detections |
|---|---|
| <img src="media/photos/yolo_exam_frames.jpg" alt="Real exam frames" width="100%"> | <img src="media/photos/gemini_detections.jpg" alt="Gemini boxes on the button" width="100%"> |

## Exploration without stopping

One frame per zone is captured from about 30 cm back while the robot keeps driving; Gemini reads it in parallel.
A full scan runs only where the plan first needs the zone. (Arena and zone poses real; route and timing illustrative.)

| Stop and look at each zone | Capture in passing, infer in parallel |
|---|---|
| <img src="media/clips/scene9_before.gif" alt="Stop and look at each zone" width="100%"> | <img src="media/clips/scene9_after.gif" alt="Capture in passing, infer in parallel" width="100%"> |

<img src="media/photos/zone2_quick_look.jpg" alt="Real quick-look frame of zone 2" width="60%">

## Planning

Fine-tuned Qwen3-4B (QLoRA on 5,000 generated plans, 4-bit, 2.5 GB, on the robot): 25/26 on the planner exam,
22 correct on the first call, 7.6 s per plan. The validator and command parser catch every invalid plan.

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/planner_exam_dark.png"><img src="media/charts/planner_exam_light.png" alt="Planner exam: five planners compared" width="100%"></picture>

## Robustness

Skill outcomes and recoveries from the robot's mission log, 11–17 December (development and debugging runs, not a
controlled success-rate trial).

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/resilience_outcomes_dark.png"><img src="media/charts/resilience_outcomes_light.png" alt="Skill outcomes and recoveries from the mission log" width="100%"></picture>

## Resources and the control panel

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/resources_dark.png"><img src="media/charts/resources_light.png" alt="CPU per module and memory budget" width="100%"></picture>

<img src="media/figures/headless_memory.png" alt="Desktop tools vs the headless memory budget" width="100%">

| Drive | Console | Skills |
|---|---|---|
| <img src="media/photos/panel_drive.png" alt="Drive tab" width="100%"> | <img src="media/photos/panel_console.png" alt="Console tab" width="100%"> | <img src="media/photos/panel_skills.png" alt="Skills card" width="100%"> |
| **Record** | **Arena** | **Calibrate** |
| <img src="media/photos/panel_record.png" alt="Record tab" width="100%"> | <img src="media/photos/panel_arena_map.png" alt="Arena tab" width="100%"> | <img src="media/photos/panel_calibrate.png" alt="Calibrate tab" width="100%"> |

Panel screenshots were captured against the bridge simulator.

## Project

<picture><source media="(prefers-color-scheme: dark)" srcset="media/charts/commit_timeline_dark.png"><img src="media/charts/commit_timeline_light.png" alt="Commits per day by subsystem" width="100%"></picture>

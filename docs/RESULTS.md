# Results

Full final demo on video: **[youtu.be/aENl6vv12Lw](https://youtu.be/aENl6vv12Lw)**.

Sections follow the final presentation ([slides, PDF](EE405_Team5_Presentation.pdf)) and use its figures and wording;
material that did not fit in the 8-minute talk is added under each section. Animations are rendered from the robot's URDF in the
[3D viewer](urdf_viewer/); the methods behind every number are in [PRESENTATION_NOTES.md](PRESENTATION_NOTES.md).

## Summary of measured improvements

| | |
|---|---|
| **2.5×** | top speed, 0.2 → 0.5 m/s |
| **< 5 mm** | docking, from 4 cm |
| **< 0.6°** | heading, from 17° |
| **+83°** | rear coverage, from 0 |
| **2.4 mm** | arm residual, from 8 mm |
| **0.01°** | wrist error, from 32° |
| **12/13** | cubes correct, from 7/13 |
| **7.6 s** | per plan, 25/26 correct |

190 commits · ~35k lines of our code · 230+ automated tests

## Navigation

### Mapping, localisation and planning

<img src="media/slides/arena_zones.png" alt="The arena occupancy map built on the robot, 52 by 76 cells at 5 cm, with the recorded home pose and the three zone poses" width="40%">

- **Mapping:** slam_toolbox, 5 cm grid (52 × 76 cells); hand-verified corrections; zone poses and reference scans recorded with our zone_recorder
- **Localisation:** AMCL with the omnidirectional motion model (500–2000 particles); scan-consistency check before every drive; final approach by lidar ICP against the zone’s reference scan
- **Planning and control:** Nav2 MPPI controller, omni model, 20 Hz, 700 samples × 56 steps (2.8 s horizon); custom AxisAlignCritic plugin
- **Costmaps:** Saved map + lidar + rear depth cloud (voxel layers), measured 32 × 25 cm footprint, obstacle memory

### Rear obstacle sensing with the wrist camera

| LIDAR ONLY | LIDAR + REAR DEPTH |
|---|---|
| <img src="media/clips/scene1_before.gif" alt="3D render of the robot model: lidar covers the front 210°, a 150° blind wedge behind hides an obstacle" width="100%"> | <img src="media/clips/scene1_after.gif" alt="3D render of the robot model: in the travel pose the wrist depth camera faces backward and the obstacle behind is marked in the costmap" width="100%"> |

- Travel pose orients the wrist camera backward: **+83°** horizontal coverage
- Only a **−3° to +6°** band of the depth image is used, so the floor is never marked
- Fused in the costmap with lidar and map walls; enabled only once the arm reaches the pose

**Coverage, lidar only vs lidar + rear depth camera**

<img src="media/charts/sensor_coverage.png" alt="Diagram: the lidar covers the front 210° and leaves 150° behind blind; with the rear depth camera an extra 83° behind the robot is covered" width="100%">

### Zone docking by lidar scan matching

<img src="media/clips/scene4_after.gif" alt="3D render: live lidar scan points aligned to the zone's saved reference scan at the desk" width="70%">

- **4 cm → < 5 mm** position error, AMCL only vs ICP (2–3 mm measured at all three zones)
- **17° → < 0.6°** heading error
- Staging pose → straight approach stopping 4 cm short → ICP against the reference scan → iterative correction → AMCL re-anchored
- Replay with known offsets: with the back wall occluded, ICP reported 93–100% inliers yet recovered no offset. ICP is now used only when the wall is visible.

**Lidar reference scans recorded at each zone (used for ICP docking)**

<img src="media/charts/zone_scans.png" alt="Lidar reference scans of zone 1, zone 2, zone 3 and home, with the robot footprint" width="100%">

### Narrow passages: align, then creep

| NAV2 ONLY | ALIGN AND CREEP |
|---|---|
| <img src="media/clips/scene3_before.gif" alt="3D top view: the robot approaches a narrow gap at an angle and clips the obstacle" width="100%"> | <img src="media/clips/scene3_after.gif" alt="3D top view: the robot stops before the gap, lines up its narrow axis with the gap centre, then creeps straight through" width="100%"> |

- **Obstacle memory** kept in both costmaps when out of view
- **Alignment** 50 cm before the opening, on every leg
- **Lidar-centred creep** when Nav2 stops making progress
- An earlier **gap mode** passed in simulation but degraded on hardware and was reverted

### Localisation checks and map corrections

If the initial pose arrives before AMCL is active, AMCL keeps its default (0, 0, 0°), inside the wall inflation, and
MPPI finds no path. goto now refuses to drive when the lidar scan does not fit the map at the AMCL pose and re-anchors
from the home reference scan. SLAM artefacts (a 10 cm-thick wall, phantom doorway cells) were corrected by hand,
each against a lidar scan.

<img src="media/figures/localisation_guard.png" alt="Start area of the real map: AMCL default pose inside the wall inflation vs the recorded home pose" width="100%">

<img src="media/charts/map_evolution.png" alt="Four versions of the arena map, with the cells later corrected by hand circled" width="100%">

## Control

### Holonomic base with wheel-aware velocity limiting

| DIFFERENTIAL-STYLE MOTION | AXIS-ALIGNED HOLONOMIC MOTION |
|---|---|
| <img src="media/clips/scene12_before.gif" alt="Animation on the arena map with the robot URDF: the robot turns in place and drives, or moves diagonally at about 0.38 m/s" width="100%"> | <img src="media/clips/scene12_after.gif" alt="Animation on the arena map with the robot URDF: the mecanum base drives then strafes along its axes at 0.54 m/s" width="100%"> |

- **0.2 → 0.5 m/s** under Nav2: vendor cap bypassed by topic re-routing, firmware unchanged
- **wheel_limiter:** wheel demand \|vx\|+\|vy\|+0.21\|ω\| kept ≤ 0.52 m/s by scaling the whole command
- **AxisAlignCritic** (C++, MPPI): rotates ≤ 45° so a body axis follows the path

**Per-wheel speed demand vs direction of travel**

<img src="media/figures/mecanum_limit.png" alt="Chart: per-wheel speed needed vs direction of travel for a mecanum base, the 0.52 m/s wheel limit, and the speed after wheel_limiter" width="100%">

### Arm calibration using the wrist camera

| UNCORRECTED: COMMANDED VS MEASURED | CORRECTED: RESIDUALS |
|---|---|
| <img src="media/clips/scene7_before.gif" alt="Animation with the robot URDF replaying the 14 real calibration points: commanded and camera-measured fingertip positions with error vectors, mean raw error 15.6 mm" width="100%"> | <img src="media/clips/scene7_after.gif" alt="Animation with the robot URDF: residual error vectors after the calibration correction, magnified four times" width="100%"> |

- The gripper hovers over a 1-, 2- or 3-cube stack; the wrist camera measures the true fingertip position.
- 3D affine model plus damped residual map, applied to every pick, place and press.
- **2.4 mm** mean residual (4.0 mm max) over 14 points at three heights

**Commanded vs measured fingertip positions (top view) and mean 3D error**

<img src="media/charts/arm_calibration.png" alt="Chart: commanded vs camera-measured fingertip positions for the loose and the tightened elbow, and mean 3D error raw vs corrected" width="100%">

### Diagnosing a systematic 3 cm grasp offset

<img src="media/slides/rulercheck.jpg" alt="Contact sheet of the robot's wrist camera: the same box opening seen from six look poses during the ruler check with the loose elbow" width="100%">

*Wrist-camera frames, loose joint (11 Dec): one opening seen from six poses, located 3–5 cm apart.*

1. **H1 box height:** corrected to 63.5 mm; error increased
2. **H2 battery sag:** recharged 9.3 → 11.8 V; error unchanged
3. **Measurement:** objects of known size (30 mm cube, 38 mm opening) imaged from six look poses
4. **H3 focal length:** rms 11 mm · **H4 camera offset:** contradicts desk calibration
5. **H5 camera pitch 11.5°:** fits all data, but the mount is rigid
6. **Cause:** joint 3 had ~10° of backlash under load

Joint-3 offset measured after each tightening; compensated in every command and joint reading: **7.6° · 6.1° · 3.7° · 2.6° · 4.6°**

**Joint-3 offset after each tightening**

<img src="media/charts/j3_sag_offsets.png" alt="Bar chart of the joint-3 offset: 7.6° loose, 6.1° and 3.7° after tightening, 1.1° held by hand, 2.6° and 4.6° after later tightenings" width="100%">

### Joint-3 droop and its compensation

| UNCOMPENSATED | OFFSET COMPENSATED + CALIBRATION MAP |
|---|---|
| <img src="media/clips/scene5_before.gif" alt="Animation with the robot URDF: translucent commanded arm reaches the cube while the actual arm droops lower and the grasp misses" width="100%"> | <img src="media/clips/scene5_after.gif" alt="Animation with the robot URDF: with the joint offset compensated the arm reaches the cube and grasps it" width="100%"> |

- Offset measured with known-size objects after each tightening: **7.6° → 3.7° → 2.6° → 4.6°**
- Subtracted from every joint-3 command and added to every reading
- Reach-dependent sag term: 7.5 mm per 0.1 m beyond 0.20 m

### Wrist orientation in the inverse kinematics

The wrist sign was chosen by a test valid only for a vertical tool, so every leaning grasp was 20–32° off the cube.
A numeric solution brings it to ≤ 0.01° over 1,620 test poses, with a regression test on leaning tools.

| Sign error: jaws 26° off the cube | Numeric solution: jaws square to the faces |
|---|---|
| <img src="media/clips/scene11_before.gif" alt="Sign error: jaws 26° off the cube" width="100%"> | <img src="media/clips/scene11_after.gif" alt="Numeric solution: jaws square to the faces" width="100%"> |

<img src="media/figures/wrist_ik.png" alt="Top-view diagram: jaws 26 degrees off the cube before, square after" width="100%">

### Insertion into the 36 × 38 mm opening

At full reach the tool leans 30–40°; a 30 mm cube tilted 30° spans 41 mm against a 36 mm opening. The cube is staged
beside the opening, the cube-to-opening offset measured in one image, the forward axis lined up first, and the cube
lowered 10–18 mm into the opening with a single tool lean before release. One verified insertion on hardware; other
attempts wedged and were handled by an unwedge routine.

| Tool leaning 35°: the cube wedges on the rim | One lean, lowered into the opening, then released |
|---|---|
| <img src="media/clips/scene6_before.gif" alt="Tool leaning 35°: the cube wedges on the rim" width="100%"> | <img src="media/clips/scene6_after.gif" alt="One lean, lowered into the opening, then released" width="100%"> |

<img src="media/figures/hole_wedge.png" alt="Diagram: a cube tilted 30 degrees spans 41 mm against the 36 mm opening; held level and lowered 1 cm it goes in" width="100%">

<img src="media/photos/hole_staged.jpg" alt="Wrist camera: cube staged beside the opening" width="60%">

## Perception

### Cube detector fine-tuned on synthetic views

<img src="media/slides/yolo_training.png" alt="Chart: training curves of the fine-tuned cube detector and its exam on 26 real frames, team model vs retrained" width="100%">

| Held-out real frame | Gemini detections: picture, button, hole |
|---|---|
| <img src="media/slides/exam_frame.jpg" alt="Real robot camera frame from the detector exam at zone 2" width="100%"> | <img src="media/slides/gemini_detections.jpg" alt="Robot camera frame with Gemini's labelled boxes for picture, button and hole" width="100%"> |

- 1,462 synthetic views rendered with the robot’s camera geometry onto real arena frames
- Correct class **7/13 → 12/13**; button false positives **3 → 0**

**Held-out real frames from the detector exam**

<img src="media/photos/yolo_exam_frames.jpg" alt="Contact sheet of real robot camera frames used in the detector exam" width="100%">

### Image capture without stopping

| STOP AND LOOK AT EACH ZONE | CAPTURE IN PASSING, INFER IN PARALLEL |
|---|---|
| <img src="media/clips/scene9_before.gif" alt="Animation on the real arena map and zone poses: the robot stops at each zone, takes an image and waits before continuing" width="100%"> | <img src="media/clips/scene9_after.gif" alt="Animation on the real arena map and zone poses: the robot passes each zone about 30 cm back, captures an image and keeps driving" width="100%"> |

| | | |
|---|---|---|
| <img src="media/slides/zone1.jpg" alt="Robot quick-look photo of zone 1" width="100%"> | <img src="media/slides/zone2.jpg" alt="Robot quick-look photo of zone 2" width="100%"> | <img src="media/slides/zone3.jpg" alt="Robot quick-look photo of zone 3" width="100%"> |

Real quick-look frames. Gemini processes each (2–10 s) while the robot drives on; a full scan runs only where the plan first needs the zone.

## Planning

### Fine-tuned planner with plan validation

existence check → Qwen3-4B (fine-tuned) → validator simulates → repair → retry → Gemini → rules

<img src="media/slides/planner_exam.png" alt="Chart: plans passed out of 26 and seconds per plan for five planners; the fine-tuned qwen3:4b passes 25 of 26 in 7.6 s" width="100%">

- **25/26** — 22 correct on the first call, 7.6 s mean, on the robot
- **5,000** — training plans: 32 templates × 183 paraphrases, labels generated by the rule planner and checked by the validator (QLoRA)
- **2,500 → 240** — prompt tokens; at ~8 tokens/s, shorter outputs account for most of the speed-up

## Robustness

### Failure detection and recovery

<img src="media/slides/resilience_outcomes.png" alt="Chart from the robot's mission log, 11 to 17 December: skill outcomes per skill and counts of each kind of recovery" width="100%">

- **Missed grasp** → new close-up, re-aim from the colour blob
- **Unreachable zone** → second attempt before planning
- **Failed step** → set down, rescan, re-plan from the observed state (≤ 2)
- **Persistent failure** → return home and report the cause

*Skill calls from the robot’s mission log, 11–17 Dec, including development and debugging runs; not a controlled success-rate trial.*

## Control panel

### Why headless: the 8 GB memory budget

<img src="media/slides/headless_memory.png" alt="Chart: desktop tools on the robot use about 1.6 GB (VS Code server 658 MB, NoMachine 483 MB, GNOME 433 MB); the headless mission budget leaves 260 MB free with the planner loaded, so desktop tools do not fit" width="100%">

- Robot side: a single **64 MB** bridge at **< 1% CPU**. Interface, terminals, recording and speech run on the laptop.
- Planner loaded on demand and unloaded after 2 min
- Frames decoded only on request: **40% → 12%** CPU
- Per-module CPU and RAM logged every 2 s

**CPU per module during a mission (10 Dec) and memory budget**

<img src="media/charts/resources.png" alt="Chart: CPU per module during a mission and the 7.6 GB memory budget with the planner loaded" width="100%">

### Full visibility of a headless robot

<img src="media/slides/panel_mission.png" alt="Control panel Mission tab while executing: step cards with the current step highlighted, the latest camera image with a detection box, the live arena map and the latest image per zone" width="100%">

- **Plan as step cards:** completed, current and next steps
- **Plain-language log:** plan steps and ROS messages rewritten for the operator
- **Live map:** robot pose, trail, goal, every detected object; drag to set the pose
- **Latest image per zone** with detections, including quick-look frames
- **Voice:** push-to-talk and robot speech on the laptop

### Operation, debugging and data collection from one page

| Drive | Console | Skills |
|---|---|---|
| <img src="media/photos/panel_drive.png" alt="Drive tab: on-screen teleoperation pad with speed controls and the servo table" width="100%"> | <img src="media/photos/panel_console.png" alt="Console tab with split terminal panes over SSH" width="100%"> | <img src="media/photos/panel_skills.png" alt="Skills card: run any single skill with parameters and see its result history" width="100%"> |
| **Drive:** dead-man teleoperation (0.4 s watchdog), servo table, arm poses | **Console:** SSH terminals with tabs and split panes | **Skills:** run any single skill and see each result |
| <img src="media/photos/panel_record.png" alt="Record tab: rosbag topic checklist with presets, size and free disk" width="100%"> | <img src="media/photos/panel_arena_map.png" alt="Arena tab: guided remapping steps and zone recorder" width="100%"> | <img src="media/photos/panel_calibrate.png" alt="Calibrate tab: arm check, camera latency, speech self-test and guided arm calibration" width="100%"> |
| **Record:** rosbag presets, live size, auto-stop at 500 MB | **Arena:** guided remapping and zone recording | **Calibrate:** arm check, latency, guided calibration |

## Project history

**Commits per day, by subsystem (classified from the commit messages)**

<img src="media/charts/commit_timeline.png" alt="Stacked bar chart of commits per day from 4 to 17 December by subsystem, and totals per subsystem" width="100%">

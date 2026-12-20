# Presentation notes: EE405 Team 5 final demo

Raw material for the slides: for each part of the robot, the problem we hit, how we measured it, what we
changed, and the numbers before and after. Everything here comes from the project log ([development log](DEVELOPMENT_LOG.md)),
`VENDOR_CHANGES.md`, the test scripts and the recordings on the robot. Dates are December 2026.

**How to read the numbers.** "Measured" means a script or a recording produced it. "Observed" means someone
watched the robot and reported it. Where a number rests on a single run, it says so. Section 12 lists what is
still unproven, so nothing on a slide claims more than we have.

## 1. The task in one slide

A JetRover (mecanum base, 5-joint arm with a camera on the wrist, lidar, Jetson Orin Nano 8 GB) is put in an
arena with three zones. Each zone has one of nine pictures and some of: red, green and blue cubes, a button,
a box with a hole. It gets a spoken command such as *"stack the cube at the cat on the cube at the apple,
then press the red button"*. It then explores the three zones, builds a world model, plans with a language
model running on the robot, executes the plan and speaks its progress.

- First full mission on the real robot: 8 December ("stack blue on red").
- Full mission with a place reference, a stack and a button press: 10 December.
- 133 commits between 4 and 11 December; the code, the notes and every measurement below are in the repository.

# Part A: system architecture

Sections A1 to A11 describe the whole system as it stands. Part B (sections 2 onward) is the story of the
problems and fixes.

## A1. Hardware

| Part | What it is | Facts that shaped the design |
|---|---|---|
| Robot | Hiwonder JetRover, four mecanum wheels | drives forward, sideways and turns; chassis 32 × 25 cm (measured) |
| Computer | NVIDIA Jetson Orin Nano, 8 GB, 6 cores, JetPack R36.3 | the 8 GB is shared by the CPU and the GPU; this is the tightest resource |
| Lidar | 2D, mounted 15.7 cm above the floor, facing backward in its own frame | sees only the front 210°; minimum range 15 cm, so it is blind within 7.5 cm of the body front; desks are 16.5 cm high, only 8 mm above it |
| Camera | Orbbec Dabai depth camera on the wrist (link 4 of the arm), 640 × 360 colour and depth | it is the only camera, and it moves with the arm; depth is unusable closer than 25 cm |
| Arm | 5 bus servos (joints 1 to 5) plus a gripper servo; 240° per servo over 1000 steps = 0.24° per step | reach at desk height about 38 cm from the robot centre; link lengths 12.9 cm + 12.9 cm + 16.7 cm to the fingertips |
| Gripper | parallel jaws, one servo | open 120, closed 550; a reading under 524 after closing means a cube is held (506 to 514 with a cube, 530 to 548 on nothing) |
| IMU | on the controller board, mounted upside down | the transform tree handles it |
| Odometry | **open-loop**: integrates the commanded speed | no wheel feedback reaches the position estimate, so commands must stay within what the motors can do |
| Battery | 3-cell lithium pack, 12.6 V full | under about 10 V the arm sags and servos stop answering |
| Audio | no microphone, no usable speaker | the laptop records and plays; the robot recognises and synthesises |

**The arena:** 2.5 × 3.9 m, three zones built as alcoves, each with a 20 × 31 cm desk 16.5 cm high, one A4
picture on the back wall (one of nine: cat, dog, apple, bicycle, zebra, airplane, bird, cow, horse), and some of:
three cubes (29 × 29 × 30 mm; red, green, blue), a red button (4 cm tall, 8 cm wide), a box 30 × 20 × 6.35 cm
with a 36 × 38 mm opening.

## A2. Software stack

| Layer | What we use | Version / size |
|---|---|---|
| Middleware | ROS 2 Humble, Python and C++ nodes | robot on ROS domain 11; simulator on 50; tests on 42, 77, 87 so they can never move the robot |
| Navigation | Nav2: AMCL localisation (omni motion model, 500 to 2000 particles), MPPI controller (omni, 20 Hz, 700 sampled paths × 56 steps of 0.05 s = 2.8 s look-ahead), voxel costmaps | vendor package, our parameters and one C++ plugin |
| Mapping | slam_toolbox, map saved once | 49 × 77 cells at 5 cm |
| Cube detection | YOLOv8s-pose (Ultralytics 8.3.97, PyTorch 2.4.0 on the GPU) | 23 MB, 3 classes, 4 keypoints per cube |
| Picture, button, hole recognition | Gemini Flash (online, the only online model allowed), stock YOLOv8s as the offline fallback for pictures | 1 to 2 frames per zone |
| Planner | fine-tuned Qwen3-4B (4-bit, 2.5 GB) served by ollama 0.40.18; Gemini Flash second; command rules last | about 8 tokens per second on this GPU |
| Speech in | whisper.cpp 1.9.6, model base.en, on the GPU | about 0.5 s per command |
| Speech out | piper 1.2.0, voice en_US-lessac-medium | about 0.3 s per sentence |
| Vision maths | OpenCV 4.10, NumPy | our own kinematics, no MoveIt |

**Our code** (all written during the project):

| Package | Lines | What |
|---|---|---|
| `demo_mission/` nodes and libraries | 8,300 in 15 files | skills, mission, planner, world model, vision, speech |
| `demo_mission/scripts` | 3,550 in 23 files | calibration, exams, recorders, dataset generator, control bridge |
| `demo_mission/test` | 1,600 in 5 files | 63 unit tests plus dry runs |
| `team5_sim/` | 1,590 in 9 files | the simulator |
| `yolo_detector/` node and tools | 1,240 in 11 files | detector node, synthetic data, training, exam |
| `team5_nav_plugins/` | 180 (C++) | the MPPI axis-alignment critic |

The largest single files: `skills_impl.py` 2,330 lines (all manipulation), `llm_planner.py` 1,320,
`skill_server.py` 950 (docking and skill services).

## A3. The big picture

```
                     LAPTOP                                  ROBOT (Jetson Orin Nano, headless)
 ┌───────────────────────────┐   HTTP 8765 (voice in)   ┌──────────┐  command   ┌─────────────────┐
 │ microphone  ─────────────────────────────────────────▶│ asr_node │───────────▶│ mission_manager │
 │ speaker     ◀───────────────── HTTP 8766 (voice out) ─│ tts_node │◀── say ────│  state machine  │
 │ control panel ◀──────────────▶ HTTP 8770 (bridge) ────────────────────────────▶│                 │
 └───────────────────────────┘                                                    └───┬─────────┬───┘
                                                                         plan request │         │ skill calls
                                                              ┌───────────────────────▼──┐   ┌──▼────────────┐
                                                              │ llm_planner              │   │ skill_server  │
                                                              │ model → validator → rules│   │ goto scan pick│
                                                              └───────────▲──────────────┘   │ place press   │
                                                                          │ world model      └──┬───┬───┬────┘
      ┌──────────────┐  cubes   ┌──────────────────┐  items   ┌───────────┴──────┐  Nav2 goal │   │   │ servo commands
      │ yolo detector │─────────▶│ skills (scan)    │─────────▶│ world_model_node │◀───────────┘   │   ▼
      └──────▲───────┘          │                  │          └──────────────────┘   look poses   │  arm + gripper
             │ colour image      │   vlm_detector   │◀── picture / button / hole (Gemini Flash)    │
      ┌──────┴───────┐          └──────────────────┘                                               ▼
      │ wrist camera  │── depth ─▶ depth_obstacles ─▶ ┌──────────────────────────────┐  speed  ┌──────────────┐
      └──────────────┘                                │ Nav2: AMCL + costmaps + MPPI  │────────▶│ wheel_limiter │─▶ motors
      lidar ──────────────────────────────────────────▶│ (saved map + lidar + camera)  │         └──────────────┘
                                                        └──────────────────────────────┘
```

Three design rules hold the system together:

1. **Every capability is a skill behind one service type.** `goto`, `scan_zone`, `pick`, `place_on`,
   `press_button` each take one string and return success plus a sentence. The planner, the mission manager,
   a person at a terminal and the control panel all use the same seven calls.
2. **Custom data is JSON in a plain string message.** No custom message types had to be built, so three
   people could work in parallel against a written interface contract (`NODE_MAP.md`).
3. **The language model only plans.** Exploration is scripted, every plan is checked by code before the
   robot moves, and every skill checks its own result.

## A4. The nodes

| Node | Job | Main inputs | Main outputs |
|---|---|---|---|
| `mission_manager` | the state machine: listen, explore, plan, execute, recover, go home | command text, world model | skill calls, plan requests, speech, mission state |
| `llm_planner` | command + world model → checked list of skill calls | plan request | plan or a spoken reason why not |
| `skill_server` | the seven skills; docking; arm safety; stop | Nav2, lidar, map, cube detections, joint states | wheel speeds while docking, servo commands, position resets |
| `world_model_node` | merges detections into one list of things with positions | detections | the world model (latched) |
| `vlm_detector` | one camera frame → picture, button, hole with map positions | colour and depth image | detections |
| `yolo_pose_node` | every camera frame → cubes with colour, position, orientation | colour image | cube list |
| `depth_obstacles` | depth image → thin obstacle cloud for the rear | depth image, arm pose | obstacle points at 8 Hz |
| `wheel_limiter` | keeps every wheel within its speed limit, slows near the goal | Nav2 speed command, path | motor speed command |
| `asr_node` | speech → text (HTTP from the laptop) | WAV upload | command text |
| `tts_node` | text → speech (HTTP to the laptop) | sentence | WAV, "done" signal |
| `zone_recorder` | records zone poses and reference lidar scans | AMCL pose, lidar | `arena_zones.yaml`, scan files |
| `panel_bridge` | HTTP bridge for the laptop control panel | status, logs, camera | commands, stop, bring-up |

## A5. Perception: how the robot knows what is where

**Cubes (local, every frame).**
1. YOLOv8s-pose finds each cube and four keypoints on its top face, with a colour class.
2. A colour check on the pixels inside the keypoints overrides the class when it is clear (red = hue up to
   20 or from 160; a 70 % majority of the coloured pixels is enough). A black patch is rejected.
3. **Position without depth:** the line of sight through the cube's centre is intersected with the plane the
   cube top must lie in (desk height + 3 cm per level). The camera pose comes from the arm's joint angles.
   Depth is only used to decide the stack level, and only beyond 25 cm.
4. During a scan the arm visits six look poses. Detections are clustered; a cube counts with confidence of
   at least 0.5, or with 10 or more detections at 0.3 or better. Cubes further than 50 cm are ignored.
   Red detections at the button are dropped. At the start of a mission at most one cube per desk is kept.
5. Stack level: a colour whose detections from different look poses agree clearly better at level 2 or 3,
   and that has another cube under that spot, is a stacked cube.

**Pictures, button, hole (online, once or twice per zone).** One frame goes to Gemini Flash, which returns
labelled boxes. The box centre plus depth gives a map position. Several Flash models are asked in a staggered
way with a 22 s deadline; the stock detector on the robot is the offline fallback for the picture.

**The hole box** is recognised without any model: a truly black four-sided patch in a bright plain surface.

**World model.** One entry per thing, in map coordinates, with the zone it belongs to. One cube per colour.
A cube seen 5 cm or more from its stored place replaces the old entry; a cube the robot placed itself keeps
its height; a cube put in the hole is flagged.

## A6. Getting around

| Stage | Method | Accuracy |
|---|---|---|
| Global position | AMCL on the saved map | centimetres, occasionally much worse |
| Driving | Nav2 with the MPPI controller on a costmap of saved map + lidar + rear camera | stops at a staging pose 10 cm clear of everything |
| Approach | straight creep on AMCL, stopping 4 cm short | 1 mm to 4 cm |
| Final position | lidar scan matched to the scan saved when the zone was recorded (ICP), in move-stop-measure steps | under 5 mm and 0.6° |
| Afterwards | AMCL is reset to the known zone pose | stops error building up over a mission |

Speed path: Nav2 → velocity smoother → `wheel_limiter` → motors, limited to 0.5 m/s and 1.0 rad/s overall and
0.52 m/s per wheel, slowing to 0.08 m/s within 10 cm of the goal. While a cube is held the robot's outline
used for planning grows a tail at the back, because the gripper sticks out behind the chassis.

## A7. Manipulation

- **Kinematics:** our own forward and inverse kinematics for the 5-joint arm (no MoveIt). The tool points down
  and may lean 0 to 50° away from the robot; beyond about 22 cm of reach it has to lean.
- **Corrections applied to every arm command, in this order:** the calibration map (3D, from 14 measured
  points, residual 2.4 mm mean); the elbow offset of 3.7°; the grab offset (9 mm back, 15 mm down).
- **Pick:** take a close-up of the cube → aim at its top-face centre, gripper turned to the cube's angle →
  descend, close, check the gripper reading → if it missed, take a new close-up and aim from the colour blob
  instead of the detector → lift.
- **Place on a cube:** turn the held cube to the target's angle, release 4 mm above it, then look: the colour
  at the new top face decides whether the stack holds (and a distance limit of 2.9 cm).
- **Press the button:** close-up, then press 22 mm into a button of known height and hold for one second.
- **Into the hole:** relative, by camera (section 11).
- **Safety:** every joint path is checked against the robot's own body and the floor; poses stay inside the
  servo range; one skill at a time; stop never moves the arm.

## A8. Thinking

**Mission state machine:** `IDLE → LISTENING → EXPLORING → PLANNING → EXECUTING → DONE / FAILED`, with
`CANCELLED` from anywhere. The robot returns to its start pose after every mission, including failed ones.

**Planning pipeline, in order of trust:**
1. Rules first: if the command names a cube colour, picture, hole or button that is not in the world, the
   robot says so and no model is called. Cubes named by place ("the cube at the cat") are resolved to colours.
2. The local model writes a plan as JSON.
3. The validator simulates it step by step: where the robot is, what the gripper holds, what stands on what,
   whether each target exists. It also compares the result with what the command asked for.
4. Automatic repair: missing drives to the right zone and missing unstack steps are inserted.
5. A rejected plan goes back to the model once with the reason. Then Gemini Flash. Then the command rules
   write the plan themselves.

**Recovery during execution:** a failed stack is rescanned and retried up to twice; any other failed step
makes the robot put down what it holds, rescan and plan the whole command again from the real world, up to
twice; a zone that could not be reached during exploration gets a second try before planning.

## A9. Talking to people

- Voice in and out run through the laptop over HTTP (ports 8765 and 8766); the robot needs no audio hardware.
- The recogniser is primed with the nine picture names and corrects common mishearings ("zone three" → zone 3,
  "red queue" → red cube).
- The robot speaks the plan summary, each step, and the reason when it cannot do something.
- A control bridge (port 8770, 64 MB) lets a panel on the laptop start and stop everything, send commands,
  show the planner's reasoning and the mission state, set the map position and stop the robot.

## A10. Resource budget on the Jetson

| Item | Measured |
|---|---|
| Total memory | 7.6 GB, shared by CPU and GPU |
| Planner model loaded | 2.77 GB, entirely on the GPU |
| Free while the planner is loaded and the whole stack runs | about 260 MB |
| Control bridge | 64 MB, under 1 % CPU |
| CPU while a mission runs (10 December, 6 cores) | cube detector 62 %, navigation 58 %, skill server 49 %, camera driver 37 %, vision node 33 % of one core each |
| Desktop tools on the robot (remote desktop, VS Code) | about 85 % of one core: closed during runs |
| Disk | 58 GB, 98 % full; no room for a third model |

The model is loaded on demand for planning and unloaded after two minutes, which is why it fits at all.
Planning happens while the robot stands still.

## A11. How we tested

- **63 unit tests**: planner validator and rules, world model merging, arm geometry, the hole logic on
  synthetic images.
- **Dry runs** of the skill server and of a whole mission against mock skills, on separate ROS domains.
- **The simulator** runs the real navigation and mission code with a simulated robot: six missions, zero
  collisions in the final runs, nine bugs found before the hardware did.
- **Exams:** 26 planner commands; 26 real camera frames for the cube detector; 405 generated speech clips.
- **On the robot:** a written hardware test plan, one skill at a time, then full missions; recordings of
  camera, arm angles and logs for every difficult case.

# Part B: problems, measurements and fixes

## 2. Driving speed: the hidden 0.2 m/s cap

**Problem.** Navigation was slow and the robot's position estimate drifted. Nav2 asked for up to 0.8 m/s but
the robot crawled.

**What we found.** Nav2's output went to the topic `/cmd_vel`. The vendor driver treats that topic as phone-app
input and caps it at **0.2 m/s and 0.5 rad/s**. On top of that the odometry is open-loop: it integrates the
*commanded* speed (there are no wheel encoders in the loop), so every command the motors cannot follow
becomes position error.

**What we measured** (`demo_mission/scripts/speed_test.py`, lidar and IMU as the reference):

| | Value |
|---|---|
| Top speed per axis (forward or sideways) | 0.54 m/s |
| Top speed diagonally | about 0.38 m/s |
| Acceleration | about 1.2 m/s² |
| Turn rate | about 1.1 rad/s |

**What we changed.** This was a routing and tuning change, not a firmware change: the vendor firmware is untouched.
- Nav2's output now goes through our own node `wheel_limiter` to the uncapped topic `/controller/cmd_vel`.
- `wheel_limiter` scales each command as a whole so that no single wheel exceeds 0.52 m/s. A mecanum wheel
  has to deliver the sum of forward, sideways and turning demand, which the planner does not know.
- The planner's limits were set to what the robot can really do, so the odometry stays honest.

| Setting | Vendor | Ours | Why |
|---|---|---|---|
| Effective top speed under Nav2 | 0.2 m/s (driver cap) | 0.5 m/s | cap bypassed: **2.5× faster** |
| Planner speed limits (x / y / turn) | 0.8 / 0.6 / 1.9 | 0.5 / 0.5 / 1.0 | above 0.54 m/s the robot cannot follow and odometry drifts |
| Planner acceleration | ±3.0 m/s² | ±1.2 m/s² | measured |

**Extra:** because diagonal driving is 30 % slower than driving along an axis, we wrote a C++ planner plugin
(`AxisAlignCritic`) that turns the robot so one of its four axes points along the path. It never needs more
than a 45° turn.

## 3. Arriving at a zone: lidar scan matching instead of AMCL alone

**Problem.** The arm needs the robot within a few millimetres of a known spot. The standard localisation
(AMCL) was not that good: arriving on AMCL alone, the robot ended **1 mm to 4 cm** from the recorded spot,
and once it was **17° off in heading** while the lidar plainly showed it square to the wall.

**What we changed.** Docking in stages:
1. Nav2 drives to a staging pose at least 10 cm clear of everything.
2. The robot creeps straight in on AMCL and stops 4 cm short on purpose.
3. **Scan matching:** when a zone is recorded, about one second of lidar scans is saved. On arrival the live
   scan is matched to the saved one (ICP) and the robot moves in small move, stop, measure steps.
4. AMCL is then reset to the known zone pose, so the error does not carry to the next drive.

| | AMCL only | With scan matching |
|---|---|---|
| Position error at the zone | 1 mm to 4 cm | under 5 mm (stop criterion); 2 to 3 mm at all three zones on 8 December |
| Heading error | up to 17° seen once | under 0.6° (stop criterion) |

**A limit we found and handled.** We replayed the docking on recorded scans with known offsets of up to
8 cm and 5°:
- back wall visible: the match recovered the offset exactly (0.0 cm, 0.0°);
- back wall hidden by a rotated desk: the match recovered **nothing** (still 8 cm and 4 to 5° off) while
  reporting 93 to 100 % of points matched. With a desk edge in view it was 12 to 17 cm wrong.

So a high match score is not proof of a good match. The robot now checks that the back wall is in view
before it trusts the scan match, and otherwise stays at the AMCL position.

**An incident worth a slide.** For one hour the robot was allowed to drive the last 4 cm on AMCL. It pressed
its lidar housing against a desk edge and the lidar stopped spinning. We first blamed CPU load, which was
wrong. The fix was to always keep the 4 cm margin and to add a guard that tracks the nearest object at lidar
height, even after it drops inside the lidar's 15 cm blind range.

## 4. Seeing obstacles: the lidar is blind behind, so the arm camera looks back

**Problem.** The lidar only sees the front **210°**. The arm column blocks the rear and the vendor filter
blanks the rear 184° of every scan. It is also blind within about 7.5 cm of the front of the body. The robot
drives sideways and backwards, so it hit things it could not see.

**What we changed.**
- A travel pose for the arm in which the wrist camera faces **backward**. The depth image becomes a light
  obstacle cloud at 8 Hz.
- Only a thin slice of the view is used, between 3° below and 6° above horizontal, so the floor can never be
  mistaken for an obstacle even if the arm pose is a few degrees off.
- The saved map's walls were added to the local obstacle map, because a wall the lidar cannot currently see
  was simply missing for the planner.

| | Before | After |
|---|---|---|
| Sensors in the local obstacle map | lidar | saved map + lidar + depth camera |
| Horizontal coverage | 210° (front) | 210° front + about 83° to the rear (camera, from its focal length of 362 px at 640 px width) |
| Local map resolution | 5 cm | 2.5 cm |
| Robot outline used for planning | circle, radius 16 cm | measured rectangle 32 × 25 cm |

**What did not work, honestly.** A "gap mode" that measured a narrow gap with the lidar and drove through it
worked in simulation (35 cm gap, at least 4.9 cm clearance) and made things worse on the robot. It was
reverted. Gaps of about 35 cm are still not passable.

## 5. The arm, part 1: a bug in our own inverse kinematics

**Symptom (user's words):** "the wrist rotates in the wrong direction, grabs corners."

**Cause.** Our inverse kinematics picked the wrist rotation with a test that only holds when the tool points
straight down. As soon as the tool leaned, which is every grasp beyond about 22 cm, it fell back to the
opposite sign. The gripper was **20 to 32° off** the cube for every cube angle. It was not the cube detector
and not the servo.

**Fix.** The wrist angle is now solved numerically. Error at most 0.01° over 1620 test poses, with a
regression test that uses a leaning tool.

## 6. The arm, part 2: calibration, and the loose joint behind a week of errors

**Calibration map.** The arm does not land where the model says. We built a guided procedure
(`scripts/arm_calib.py`): the gripper hovers at 15 points across three heights, a person puts a 1, 2 or 3 cube
stack between the fingers and jogs the height, and the wrist camera measures where the stack really is. The
result is a 3D correction applied to every arm command.

| Calibration | Arm state | Fit residual (mean / max) |
|---|---|---|
| 5 December | as found | about 8 mm rms |
| 8 December | after the arm hit a desk and a wall | 4.3 / 7.9 mm |
| 11 December 00:31 | joint 3 tightened once | 4.1 / 6.8 mm |
| 11 December 01:21 | joint 3 tight, offset compensated | **2.4 / 4.0 mm** |

**The detective story.** On the hole box the grab landed 3 cm behind the cube. Finding out why took a night:

1. We suspected the box height. It was wrong (8 cm assumed, 63.5 mm real), but fixing it made things worse.
2. We suspected the battery (9.3 V). After charging to 11.8 V the error was still there.
3. We invented a measurement: record the camera at every look pose and use two objects of known size as
   rulers, the 30 mm cube top and the box opening. With the robot's model the cube measured **39 to 46 mm**
   and the same object appeared **3 to 5 cm apart** from one look to the next.
4. We fitted possible causes to those pictures. A wrong focal length did not fit (12 mm error). A camera
   shifted by 6 cm fitted the box but contradicted the desk calibration. A camera pitched by 11.5° fitted both.
5. The user then noticed joint 3 (the elbow) could be moved by hand. Holding it up made the model right at
   once (opening 34 mm, cube 32 mm). **The "tilted camera" was a loose elbow joint hanging in about 10° of play.**

| Joint 3 state | Offset measured with the rulers |
|---|---|
| loose | 7.6° |
| after first tightening | 6.1° |
| after second tightening (no play left) | 3.7°, the same in every look |
| held up by hand | 1.1° |

The remaining 3.7° is now subtracted from every arm command and added to every joint reading. After that and
a fresh calibration, a desk pick "grabbed perfectly" (user) and a cube was picked from the box top for the
first time. Before every hole insertion the robot repeats the ruler measurement on the opening and corrects
the offset if the joint has drooped.

**Lesson for a slide:** the same loose joint explains the old note "heights seen from the rest pose read
5 to 8 cm too high", which we had blamed on the depth camera for a week.

## 7. Cube detection: retraining on synthetic arena views

**Problem.** The team's cube detector (YOLOv8 pose, four keypoints on the top face) was trained on phone
pictures of cubes on a grey floor in daylight. On the robot's camera in the arena, at night, confidence fell
to about 0.4, a red cube was read as green, and the red button was detected as a red cube. Once the robot put
a cube on top of the button.

**What we did.** We had no labelled arena pictures, so we made them: 1462 synthetic views with cubes drawn
using the real camera geometry of the robot's look poses, on real arena frames with the real cubes painted
out, with real colours, shadows, stacks, blur and dim light, and exact keypoints. The model was fine-tuned
for 10 epochs on those plus the team's 45 phone pictures.

Exam on 26 real robot frames that were never used for training:

| | Original model | Retrained |
|---|---|---|
| Cubes found with the right colour class | 7 of 13 | 12 of 13 |
| Mean confidence | 0.87 | 0.93 |
| Cubes with usable keypoints | 5 | 12 |
| Wrong class | 3 | 0 |
| Button detected as a cube | 3 | 0 |

Caveats to say out loud: the exam frames contain only red and blue cubes, all in evening light, and the
frames supplied backgrounds for training (not the cubes).

Smaller fixes that mattered: a colour check on the pixels overrides the network's colour class; red
detections inside the button's box are dropped; a black "cube" is rejected (the box opening was detected as a
green cube).

## 8. Recognising pictures, the button and the hole: an online model with a safety net

- Pictures, button and hole are recognised by Gemini Flash from one or two frames per zone.
- On 8 December Google's service answered with errors (503 and 429) for minutes. We now ask several Flash
  models staggered 2.5 s apart and remember which one answered; one model replied in 2 to 10 s while four
  others failed.
- If all fail, a stock object detector on the robot names the picture. It got 9 of 9 on full views of the
  nine pictures, but confused a half-visible dog with a cat, so it refuses pictures cut off by the image edge.
- A higher look pose was added so the whole picture sheet is in view.

**A mistake worth showing.** We tried to detect the hole box from depth heights. Because of the loose joint
those heights were 5 to 8 cm off, so a box was "found" on all three desks and the button was pressed 8 cm too
high, in the air. The replacement uses no heights: a truly black four-sided patch inside a bright plain
surface is the opening. On 67 archived frames it fires once, on the one frame that has the box.

## 9. The planner: from an unreliable small model to a fine-tuned one

The planner turns the command and the world model into a list of skill calls. It runs on the robot.
The exam is 26 odd commands on four arenas, scored by simulating the plan (`scripts/plan_eval.py`).

| Planner | Passed | Right on the first call | Time per plan |
|---|---|---|---|
| qwen2.5:3b alone (8 December) | 19 of 26, and **3 wrong plans accepted** | 18 | 8 to 17 s |
| qwen2.5:3b + validator + command rules | 26 of 26 | 18 | 37 to 64 s when the rules had to rescue |
| Gemini Flash (online) | 25 of 26 (the miss was a service outage) | | 2 s typical, 30 to 60 s on bad days |
| Stock qwen3:4b | 25 of 26 | 20 | 12 to 23 s |
| **Our fine-tuned qwen3:4b** (`team5-planner`), rules switched off | **25 of 26** | **22** | **7.6 s mean** |

What made the difference, in order:

1. **A validator and a command parser.** Every plan is simulated (gripper state, what is on top of what) and
   checked against what the command asked. A plan that fails is sent back with the reason. If the model keeps
   failing, rules written from the parsed command produce the plan. This is what turned 19 of 26 with wrong
   plans accepted into 26 of 26.
2. **Fine-tuning on our own task.** We generated 5000 training and 300 validation examples: random arenas ×
   32 command templates × 183 rewordings written by Gemini Flash, with the correct plan written by the rules
   and checked by the validator. Validation used rewordings the training never saw. Training ran on a free
   Colab GPU (QLoRA), exported as a 4-bit file of 2.5 GB.
3. **A shorter conversation.** The fine-tuned model knows the rules, so its prompt shrank from about 2500
   tokens to about 240, and its answers use short steps ("goto zone_2"). The model writes only about 8 tokens
   per second on this hardware, so shorter answers are most of the speed-up.

**Real-mission planning time.** On 10 December, with the old model, planning took 72 s and 89 s in two
missions (three failed tries, then Gemini). With the fine-tuned model and the whole robot stack running,
one measured plan took 11 s. That is a single measurement, not yet a full mission.

**Side effect worth a slide: generating training data found bugs.** The data generator ran thousands of
random commands through our rules and found three bugs, one of which would have frozen the planner for ever
("stack red on green" while green stands on red). A review of the data on the PC then found that 196 of 5300
plans built a stack and took it apart again; about 155 were what the command literally asked, and the rest
exposed two more rule bugs.

## 10. Speech

- **Listening:** whisper.cpp on the robot's GPU, word error rate 0.007 on our test set, about 0.5 s per clip.
  With generated speech in several accents plus noise and echo, 395 of 405 clips were understood end to end.
- **Speaking:** piper, about 0.3 s to synthesise a sentence.
- The robot has no microphone and no usable speaker, so the laptop records and plays; the robot does the
  recognition and the synthesis.
- Not yet tested with a real human voice from the laptop.

## 11. The hole: where we are, told straight

The box opening is about 36 × 38 mm for a 29 × 29 × 30 mm cube: 3.5 to 4.5 mm of slack per side. The arm
alone is not that accurate, and the wrist camera cannot see the opening while the gripper is over it.

**Approach.** Work relative, in one picture: find the dark opening, put the cube down beside it, measure the
offset between cube and opening in a single image, and move by exactly that offset.

**Results on the robot (11 December).**
- First insertion: the green cube went in.
- Second: the red cube caught the rim and wedged.
- With the forward axis lined up first, the cube ended **centred to 1 mm and still wedged**. The cause is
  geometry: at that reach the arm cannot hold the tool vertical. It leans 30 to 40°, and a 30 mm cube
  leaning 30° is about 41 mm long.
- Re-placing the cube to remove small errors does not converge: a re-place lands about 5 mm from where it
  was meant (34.7 mm off, then 2.0, then 6.4).
- A recovery move was found by accident and kept: grip the wedged cube with the wrist turned 90°, lift it
  straight up a little, let go.

This part is **not finished**. State it as work in progress with a clear diagnosis.

## 12. Tools we built to find problems

- **A simulator without Gazebo** (`team5_sim`): base, lidar, arm, camera and simple physics in Python, running
  the real navigation and the real mission code. It found nine bugs before the hardware did and ran complete
  missions with zero collisions.
- **A session recorder** (`scripts/record_session.py`): camera frames at 5 Hz, arm angles, detections and the
  skill log with time stamps. It showed, for example, that a "successful" insertion had the user's hand in
  the picture.
- **The ruler check** (`scripts/record_looks.py`): the measurement that found the loose joint.
- **The planner exam** (`scripts/plan_eval.py`) and 63 unit tests.
- **A headless control bridge** (`scripts/panel_bridge.py`): 64 MB and under 1 % CPU on the robot, for a
  control panel on the laptop.

## 13. System lessons

- **Memory is the real limit.** 8 GB shared between navigation, the cube detector, vision and the language
  model. With the fine-tuned planner loaded only about 260 MB stays free.
- **A model silently on the CPU.** After a reboot the model server started before the GPU driver and ran
  on the CPU for days; every plan timed out at 90 s. It now waits for the GPU and checks where the model is.
- **CPU load.** Load was 19 on 6 cores because two of our nodes decoded every camera frame; decoding only on
  demand cut one of them from 40 % to 12 %.
- **Battery.** Under 10 V the arm sags and the servos stop answering. Several hours were lost testing on a
  9.3 V battery. It falls about 1 V per hour of arm work.
- **A vendor driver crash.** A servo pushed past its end stop reports a negative position, which crashed the
  vendor driver and took down every servo and the IMU. We patched it to clamp and warn.

## 14. Mistakes we made (good for a "lessons learned" slide)

- Reading "the lidar sees no back wall" as "there is a hole box". There was no box; the view was blocked.
- Blaming a lidar stall on CPU load when the robot had pressed the lidar against a desk.
- Asking for a full arm recalibration when the cube detector was not running, and when it was not needed.
- Blaming the depth camera for a week for an error caused by a loose joint.
- Accepting "93 to 100 % of scan points matched" as proof of a good docking.

The common thread: a measurement that looks confident can still be wrong, and the fix each time was a
second, independent measurement.

## 15. What is not proven yet (do not overclaim)

- The fine-tuned planner has passed the exam and one plan with the stack running, but **no full mission yet**.
- The retrained cube detector has only been examined on 13 real cubes, none green.
- The hole insertion succeeded once out of several tries.
- Docking at a zone that holds the box relies on AMCL (the back wall is hidden); the robot was placed by hand
  for the box tests.
- Voice input from a real person, and speech playback on the laptop, are untested.
- Narrow gaps of about 35 cm are not passable.

## 16. Numbers still worth collecting before the talk

These would make strong slides and we do not have them yet:

| What | How to get it |
|---|---|
| Time of a full mission, split into explore / plan / execute | run three missions; the mission log has the time stamps |
| Mission success rate | 5 to 10 runs of two or three fixed commands |
| Docking repeatability | drive to one zone 10 times, read the scan-match residual from the log |
| Pick success before and after the joint fix | 10 picks at marked spots (the "before" can only be quoted from the log) |
| Lap time at 0.2 m/s and at 0.5 m/s | time one fixed route with the cap on and off |
| Planning time old versus new model inside a mission | the planner logs seconds per call |

## 17. Where the pictures and data are (on the robot)

- `~/datasets/sessions/<time>/`: recorded attempts (frames and `log.jsonl`), including the hole runs.
- `~/datasets/cam_fit/<time>/`: frames with arm angles from the ruler checks; `sheet.jpg` is a contact sheet.
- `~/vlm_debug/frames/`: every frame sent to the picture recogniser.
- `yolo_detector/tools/eval_arena.py`: reproduces the detector exam table.
- `demo_mission/scripts/plan_eval.py`: reproduces the planner exam table.
- `demo_mission/config/arm_calib.yaml` and its `.bak_*` copies: the calibrations.
- `VENDOR_CHANGES.md`: every difference from the stock robot, with before and after values.

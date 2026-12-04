# Changes to stock JetRover behaviour

Every place where our robot behaves differently from the Hiwonder software as shipped. Read this before
updating, re-flashing or copying vendor packages, and before blaming the vendor code for something.

- **Vendor code edits** are marked `# Team5` in the source.
- **New behaviour** lives in our own packages (`demo_mission/`, `team5_nav_plugins/`).
- When you add a change: add a row here, mark vendor edits `# Team5`, and list any newly allowed vendor
  file in CLAUDE.md "Rules / decisions".

## 1. Vendor code edits

| # | What | File | Why | Undo |
|---|---|---|---|---|
| V1 | **Speed cap removed for Nav2.** The velocity smoother's output now goes to `cmd_vel_nav_smoothed` → our `wheel_limiter` → `/controller/cmd_vel`. It used to go to `/cmd_vel`. | `navigation/launch/include/navigation_base.launch.py` (remap + `wheel_limiter` and `depth_obstacles` nodes, all `# Team5`) | The driver treats `/cmd_vel` as phone-app input and caps it at **0.2 m/s and 0.5 rad/s** (`driver/controller/controller/odom_publisher_node.py`, `app_cmd_vel_callback`). Every Nav2 move ran at 0.2 m/s whatever Nav2 was set to. `/controller/cmd_vel` is uncapped. | Set the remap back to `('cmd_vel_smoothed', 'cmd_vel')` and delete the `wheel_limiter` node. |
| V2 | **Servo end-stop crash fix.** A position read outside 0..1000 is clamped and logged as a warning. | `driver/ros_robot_controller/ros_robot_controller/ros_robot_controller_node.py`, `get_bus_servo_state` | A servo pushed past its end stop reports a **negative** position (signed on the bus). The uint16 message field assert then killed the node, which took down every servo, the gripper and the IMU. **Joint limits are NOT removed:** `/servo_controller` still clamps every command to 0..1000. | Restore `data.position = state`, then run `colcon build --packages-select ros_robot_controller`. |
| V3 | **Nav2 parameters retuned.** See section 3. | `navigation/config/nav2_params.yaml`, `navigation/config/nav2_controller_mppi.yaml` | Measured robot limits and the zone-docking design. | Backups sit next to each file (`*.bak_pre_walls`, `*.bak_pre_fwd`, `*.bak_pre_speed`; older `*.bak*` predate us). |
| V5 | **Startup arm move slowed to 3 s.** `init_pose.yaml` type `action` → `servo` with the same pulses (500/765/15/220/500, gripper 500, id9 500 required by the node). | `driver/controller/config/init_pose.yaml` (`# Team5`) | The `init` action group (`~/software/arm_pc/ActionGroups/init.d6a`) moves in 1000 ms: too fast. | Set `type: "action"` again. |
| V4 | **Arena map added**, with one hand edit: the inner column of the wall behind the start (x = −0.184, y −0.25..0.25) is cleared. | `slam/maps/arena.{pgm,yaml}` (original: `arena.pgm.bak_pre_startfix`) | SLAM drew that wall 10 cm thick (the lidar never saw it from the start: blind rear), so its face was at x = −0.159, touching the chassis. With the map in the local costmap, the robot started "inside" the wall and MPPI refused every move. Now 4.9 cm clearance. Re-check if the arena is re-mapped. | Restore the backup. |

## 2. Behaviour we added (our packages)

| # | What | Where | Why |
|---|---|---|---|
| B1 | **Wheel-aware speed limiting.** Each command is scaled as a whole so no wheel exceeds **0.52 m/s** and turning stays ≤ **1.0 rad/s**; the direction is unchanged. It also slows to **0.08 m/s within 10 cm of the goal**, using a braking curve at 1 m/s². | `demo_mission/wheel_limiter.py` | Mecanum wheels need \|vx\|+\|vy\|+0.21·\|wz\|, but MPPI treats each axis separately. Odometry is **open-loop** (it integrates commanded velocity; there are no encoders), so any command the wheels can't follow makes the odometry wrong. |
| B7 | ~~Gap mode / gap assist~~ (lidar measure → align → drive through, in `wheel_limiter`): **reverted 2026-12-04**, made gap passing worse. `wheel_limiter` is back to wheel limit + slow goal approach. Code in git history (commits 641a304, ecc9c68). | | |
| B2 | **Axis-alignment critic.** MPPI turns the robot so the nearest of its four axes (forward, back, left, right) lines up with the path. | `team5_nav_plugins/` (C++ `AxisAlignCritic`, replaces `PathAngleCritic`) | Forward and sideways are equally fast (0.54 m/s), but diagonal motion only manages ~0.38 m/s. Lining up an axis never needs more than 45° of turning. It is built with `XTENSOR_USE_XSIMD` to match the Humble MPPI binary. **Narrow-passage mode (OFF: `narrow_half_width` 0 since 2026-12-04):** from each path point within the 0.6 m lookahead it looks perpendicular to the path; an obstacle (inscribed/lethal) within `narrow_half_width` (0.22 m) on BOTH sides = gap < 0.44 m → only ±x counts as aligned (sideways the robot is ~39 cm wide with the arm, forward 25 cm). **Lidar side leads:** each axis gets a preference penalty (`side_penalty` 0.6, `back_penalty` 0.6 rad-equivalent; forward 0) so it turns to drive forward whenever it can (the lidar sees only the front 210°). Independent of inflation settings. Logs `narrow passage ahead`. |
| B3 | **Two-stage zone docking.** Nav2 drives to a **staging pose** at least 10 cm clear of obstacles. `skill_server` then creeps straight in, stopping 4 cm short of the AMCL target. | `demo_mission/skill_server.py` (`goto`, `creep_to`) | The zone poses are 0–4 cm from the zone items, and Nav2's wall buffer never lets it get there. The lidar is blind within ~7.5 cm of the front of the body. |
| B6 | **Arm poses in `goto`, without stopping.** Arm → `nav` starts with the goto and swings while the robot undocks/drives; arm → startup pose starts when Nav2 reports < 0.6 m to the staging pose (`arm_switch_distance`), so it's there on arrival. The camera pauses itself once the arm leaves `nav`. The only wait is before the ICP fine dock, if the arm isn't done yet (the zone reference scans were recorded in the startup pose). 2.5 s moves through `/servo_controller` (TF stays in sync), servos 1–5 only. | `demo_mission/skill_server.py` (`arm_to`), `scripts/arm_pose.py` | The camera covers the lidar's blind rear while driving; the zone reference scans were recorded in the startup pose. The sweep was checked with `arm.path_free`: never > 3 mm past the front edge, ≥ 33 cm high there. |
| B4 | **Lidar scan matching for final positioning (ICP).** `zone_recorder` saves ~1 s of lidar scans at each zone in `config/zone_scans/<zone>.npy`. At docking, the live scan is matched to that saved scan, and the robot moves in move–stop–measure steps until it is within **5 mm / 0.6°** of where the zone was recorded. | `demo_mission/common.py` (`icp_2d`), `skill_server.py` (`fine_dock`), `zone_recorder.py` | AMCL on a 5 cm map is only accurate to a few cm, at recording time and again at every replay, so zones ended 1 mm–4 cm off. Scan matching on the walls repeats to **0.3 mm** with the robot standing still. **Re-record a zone if the walls or dividers near it change.** |
| B5 | **Depth camera obstacles.** The depth image becomes a light, filtered obstacle cloud (`/depth_obstacles/points`; step 4, 8 Hz, 0.25–2.5 m, body box removed). Only a **slit** of view rays between −3° and +6° of horizontal (robot frame) is kept, so the floor can't enter even with ~3° of TF tilt error; obstacles taller than ~30 cm are seen. While paused it publishes empty clouds (the costmap re-applies the last cloud forever otherwise). **Lidar + saved map are ground truth for walls:** camera points within 12 cm of an occupied map cell are dropped, so camera error can't pile up into tilted ghost walls above the lidar plane (the lidar can't clear them). Cloud stamp = image stamp **+80 ms**, measured with `demo_mission/scripts/calib_camera_latency.py` (spin test vs map). Both costmaps use it as a voxel-layer source (marks 8–50 cm high). **Clearing uses a second cloud** `/depth_obstacles/clear`: every slit ray with a return, walls included, capped at 2.5 m (pixels with no depth are skipped, they may be closer than 0.25 m). So a removed obstacle is freed as soon as the camera sees past it; with the wall-filtered cloud alone, rays ending on walls were never traced. Started by `navigation_base.launch.py` (`# Team5`). **Publishes only after the arm has been in the `nav` pose for 3.5 s** (`settle_s`; joint_states is the COMMANDED pose, so it reads 'nav' while the arm is still swinging and the camera TF is wrong, which smeared fake obstacles into the costmap when backing out). Camera obstacles can get an extra pad (`obstacle_pad`, points added in the cloud), **set to 0**: 5 cm made a real 30 cm gap unpassable. Pose gate tolerance 0.06 rad: in the forward startup pose the camera sees the floor with a ~8° TF pitch error, which marked the whole arena as obstacles. | `demo_mission/depth_obstacles.py` | The lidar sits 16 cm up. The camera adds obstacles behind the robot when the arm is in the `nav` pose. |
| B8 | **AMCL re-anchored at every zone.** After a successful scan-match fine dock, skill_server publishes the zone pose on `/initialpose` (σ 2 cm / 2°). | `demo_mission/skill_server.py` (`reanchor`) | Real robot 2026-12-04: AMCL was 17° off at zone_1 while the lidar showed the robot square to the wall. |
| B9 | **Arm calibration map + manipulation anchor.** Every commanded fingertip position goes through `config/arm_calib.yaml` (3D affine + damped residuals, measured with `scripts/arm_calib.py` at 1/2/3-cube heights; `grasp_height` 0.0225 = its z labels). scan_zone freezes map←odom until the next goto, so AMCL jumps at a desk can't move the arm's targets; pick/stack need the close-up to confirm the cube. | `demo_mission/skills_impl.py`, `scripts/arm_calib.py` | The vendor arm lands 1.5–3.6 cm further out than its kinematics say, ~10 % wider sideways, and sags with reach. |

## 3. Nav2 parameter values (vendor config, our values)

| Parameter | Before | Now | Reason |
|---|---|---|---|
| Footprint, both costmaps | circle, r 0.16 local / 0.1 global | rectangle **32 × 25 cm**, centred | measured. (A folded-arm notch to x = −0.225 was tried and removed: gaps are now taken forward, and the notch overlapped the wall at the start.) |
| Inflation, local | 0.20 m / scaling 8 | **0.18 m / 20** | tight; < footprint circumradius 0.229 so MPPI checks the full footprint every point (batch 700). 0.08 let the robot touch walls. | Below the footprint circumradius (0.229), MPPI checks the full footprint at every point (MPPI `batch_size` 1000 → 700 to keep 20 Hz) | small; must be ≥ footprint circumradius 0.229 m (arm notch) |
| Inflation, global | 0.25 m / scaling 10 | 0.18 m / 15 | hug obstacles; must stay ≥ 0.125 m (half robot width) |
| MPPI `vx_max` / `vy_max` / `wz_max` | 0.8 / 0.6 / 1.9 | 0.5 / 0.5 / 1.0 | measured ceiling 0.54 m/s per axis, ~1.1 rad/s (`demo_mission/scripts/speed_test.py`) |
| MPPI acceleration (`ax`, `ay`) | ±3.0 | ±1.2 | measured ~1.2 m/s² |
| Velocity smoother max / min velocity | [0.8, 0.6, 1.9] / [-0.4, -0.6, -1.9] | [0.5, 0.5, 1.0] / [-0.4, -0.5, -1.0] | same as MPPI |
| Velocity smoother accel / decel | ±2.5 (xy), ±3.2 (wz) | ±1.2 (xy), ±3.2 (wz) | measured |
| MPPI critics | … `PathFollowCritic`, `TwirlingCritic` | adds `AxisAlignCritic` (B2) | |
| Global costmap plugins | static, inflation (no live obstacles) | static, **voxel_layer (lidar + camera)**, inflation | obstacles stay on the grid after the robot turns away |
| Local costmap layers | voxel, inflation | **static (saved map)**, voxel, inflation | map walls are ground truth: walls the lidar can't currently see (blind rear) were missing for MPPI, so it drove into them |
| Local costmap voxel sources | `scan` | `scan` + `depth_cam` (mark) + `depth_clear` (clear) | camera covers the lidar's blind rear |
| Global costmap voxel sources | — | `scan` only | stale camera marks blocked gaps in the global plan; the rolling local map (3 m) forgets them |
| Local costmap resolution | 0.05 m | 0.025 m | tight gaps (robot 25 cm wide) were lost to 5 cm cell rounding |
| MPPI `CostCritic.cost_weight` | 3.81 | 3.81 (was 1.5 during the reverted gap work) | 1.5 made MPPI hug walls; in the sim it clipped a divider end with ~5 cm AMCL error, and the open-loop odometry then lost localisation (2.8 m) |
| MPPI `CostCritic.critical_cost` | 300 | 300 (was 20 during the reverted gap work) | see above |
| Goal checker | default, 0.25 m | `general_goal_checker`, stateful, xy 0.03 m, yaw 0.25 rad | arrival precision |
| Progress checker | default, 0.5 m in 10 s | 0.05 m in 10 s | the default aborted the slow final approach |

## 4. Changes outside the repo (this Jetson only)

| What | Where | Why | Undo |
|---|---|---|---|
| Open3D `LD_PRELOAD` commented out | `~/ros2_ws/.robotrc` line 10 (backup `.robotrc.bak`) | We deleted Open3D to free disk. The preload's stderr warning made every `xacro`, and so every launch, fail. | Restore the backup (Open3D would have to be reinstalled). |
| Deleted Open3D, OpenCV build dir, ccache, pip cache, torch wheel | `~/third_party_ros2/…`, `~/.cache` | Disk was 99% full. | Reinstall. |
| ollama v0.40.18, systemd service (enabled) | `/usr/local/bin/ollama`, `/usr/local/lib/ollama`, `/etc/systemd/system/ollama.service`, model in `~/.ollama` | Local planner LLM (qwen2.5:3b). | `sudo systemctl disable --now ollama`, then remove the files. |
| whisper.cpp v1.9.6 (CUDA build, half done) | `~/third_party_ros2/whisper.cpp` | Local speech-to-text. | Delete the folder. |
| Repo-local git identity | `~/ros2_ws/src/.git/config` | The global identity is the vendor's ("Aiden-Wei"). | none |

## 5. Known vendor behaviour we work around (not changed)

- **Odometry is open-loop.** `odom_publisher_node` integrates the commanded velocity, so keep commands within the measured limits (B1).
- **Servo torque flag is inverted.** `enable_torque` 1 = release, 0 = lock.
- **TF follows COMMANDED joints, not measured ones.** `joint_states` is the last command sent through `/servo_controller`. An arm posed by hand, or moved by any other path, makes TF wrong until that pose is commanded.
- **The IMU is mounted upside down.** TF handles it, but the raw gyro z is negated.
- **The lidar is mounted at 180°** (front = scan angle π), with range_min 0.15 m.
- **The lidar is blind behind the robot.** The arm's base column sits right behind it, so the raw `/scan_raw` has NO returns from ±105° to 180° (robot frame), whatever the arm pose. The vendor filter (`peripherals/config/lidar_filters_config_a1.yaml`, `LaserScanAngularBoundsFilterInPlace` −1.6..1.6 rad in the lidar frame) blanks the whole rear 184° of `/scan`. AMCL, the costmaps and ICP docking all run on the front half only. Rear sensing comes from the depth camera in the `nav` arm pose (B5). Narrowing the filter would win ~30° at the sides, but the zone reference scans would then need re-recording.
- **Depth camera minimum range is ~0.2–0.3 m.** Closer surfaces return 0 (no depth).
- **The vendor "init" action is servos 500/765/15/220** (camera 30° down, facing forward). `init_pose.yaml`'s 500/750/0/375 is the "horizontal" preset.

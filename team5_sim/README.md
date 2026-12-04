# team5_sim: lightweight demo-arena simulator (no Gazebo)

Pure Python (numpy / OpenCV / scipy). Replaces the JetRover hardware bring-up so the **real** Nav2 stack and
the **real** `demo_mission` nodes run unchanged against a simulated robot in the saved arena map.

**Always use a sim domain:** `export ROS_DOMAIN_ID=50`. The launch files and the sim skill_server refuse to
run on domain 11 (the real robot).

## Run (each in its own terminal, `source ~/ros2_ws/install/setup.zsh`)
```
export ROS_DOMAIN_ID=50
ros2 launch team5_sim sim.launch.py seed:=3                    # sim robot + robot_state_publisher + lidar filter + Nav2 (arena map)
ros2 launch team5_sim sim_mission.launch.py                    # skill_server (SIM ref scans), world_model, vlm, planner, tts (silent), mission_manager
ros2 topic pub --once /mission/command std_msgs/String "{data: 'stack blue on red'}"
ros2 run team5_sim sim_state                                   # ground truth (cubes, stacks, button, collisions, localisation error)
ros2 service call /sim/reset interfaces/srv/SetString "{data: '{\"seed\": 7}'}"   # new random items ("robot": true also resets the robot)
```
Launch args: `seed`, `table_height` (m; < 0 = `config/sim_world.yaml`, default 0.0 = items on the floor),
`gt_cubes` (true: ground-truth `/yolo_detector/cubes`; set false and run the real YOLO node instead),
`camera_rate` (4 Hz), `nav` (false = no Nav2). `sim_mission.launch.py nodes:=skill_server,world_model_node`
starts a subset; `tts_player:=auto` to hear it.

Skills one by one: `ros2 service call /skill/goto interfaces/srv/SetString "{data: zone_1}"` etc.

Zone reference scans for the ICP fine dock: `ros2 run team5_sim make_zone_scans [--compare]` writes
`config/zone_scans_sim/<zone>.npy` (raycast from each pose in `arena_zones.yaml`; map frame == sim world).
`sim_mission.launch.py` starts skill_server with `scans_dir` pointing there. Re-run it if zones are re-recorded.

## What is simulated
| Part | How | Faithful to |
|---|---|---|
| Base | `/controller/cmd_vel` (uncapped) and `/cmd_vel` (capped 0.2 m/s, 0.5 rad/s), **latched** (no timeout) like the driver; mecanum wheel speeds clipped per wheel at 0.54 m/s, 1.2 m/s² per wheel, wz ≤ 1.1 rad/s, 2 % slip noise | measured limits (VENDOR_CHANGES B1); diagonal ≈ 0.38 m/s falls out of the per-wheel clip |
| Odometry | `/odom` + TF odom→base_footprint integrate the **commanded** velocity; yaw = true yaw + small gyro drift (EKF with IMU yaw) | open-loop odom_publisher + EKF |
| Collisions | footprint 32×25 cm vs live walls and tables; the robot stops and an ERROR + `/sim/state.collisions` entry is logged | — |
| Lidar | 1080 beams, 7.6 Hz, at base (0.09, 0, 0.157), frame `lidar_frame` (yaw π), 0.15–12 m, 5 mm noise, no returns at robot angles ±105°..180° (cage); the vendor `laser_filters` chain makes `/scan` | sllidar A1 + vendor filter |
| Arm | `/servo_controller` (pulse/rad/deg) moves servos 1-5, 9, 10 linearly over `duration`; `/controller_manager/joint_states` = **commanded** pulses (jump at command time, flipped, init 500 / r_joint 700); `bus_servo/get_state` = **true** interpolated pulses; gripper reads ≈514 on a cube, ≈548 closed on nothing | servo_controller / ros_robot_controller |
| TF | real URDF via `jetrover_description/robot_description.launch.py` (joint_state_publisher from `/controller_manager/joint_states` + robot_state_publisher) + camera static frames `depth_cam_link → depth_cam_color_frame → depth_cam_color_optical_frame` | real launch |
| Camera | 640×360 rgb8 + registered 16UC1 depth (mm, 0 below 0.2 m), K fx=fy 362.1, cx 319.3, cy 178.6, rendered from the **true** robot + arm pose (URDF FK) at 4 Hz by a small rasteriser (`render.py`) | Dabai topics / frames |
| World | walls = saved map cells extruded 0.4 m; tables (config), cubes 3 cm (R/G/B), red push button on a dark base, hole (opening in the table, the whole table), one 15 cm picture card per zone (Noto Color Emoji PNGs, Apache-2.0, `assets/pictures`) | user's description |
| Manipulation | gripper closing (pulse passes 480) with the fingertip ≤ 2 cm (xy) from a cube centre and at cube height grasps it (if the fingers are within 35° of the cube faces); opening (< 470) drops it straight down onto the highest support (cube top → stack, table, floor, or **into the hole**); cubes resting on a picked cube fall; fingertip ≥ 3 mm below the button top within its radius presses it (latched); fingertip > 5 mm into the table/floor or carried cube pushed into something = collision | simple rules |

## Known gaps
- Table height is unknown (question for the team). Tables ≥ 0.157 m are seen by the lidar, > 3 cm block the body.
- The map's blobs at the zones are not seen by the real lidar in the 2026-12-02 zone scans, so they are removed
  for the sim lidar/collisions/camera (`lidar_clear` in `config/sim_world.yaml`); AMCL still uses the real map.
- Arm vs world collisions are only checked at the fingertip / carried cube (no link geometry), robot body not rendered.
- Rendered images are flat-shaded; the real YOLO model finds the rendered cubes but its keypoint check rejects
  most of them, hence `gt_cubes:=true` by default.
- Wall-clock time (no `/clock`); everything runs in real time.

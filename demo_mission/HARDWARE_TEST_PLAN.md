# Hardware test plan: manipulation skills

Written 2026-12-04. All of this has passed offline dry runs only (`test/skill_server_dry_run.py`, ROS_DOMAIN_ID=77). Run it on the robot **one skill at a time**, with a hand near the power switch and the robot docked at a zone.

## 0. Before starting
- **Measure the zone table height.** Pass it as `table_height` (metres). With items on the floor, it is 0.
- **Rebuild yolo_detector** so that `/yolo_detector/cubes` exists:
  ```
  colcon build --packages-select yolo_detector
  ```
- **Re-run the offline test first.** It must print `ALL PASS`:
  ```
  cd ~/ros2_ws/src && ROS_DOMAIN_ID=77 PYTHONPATH=$PWD/demo_mission:$PYTHONPATH python3 demo_mission/test/skill_server_dry_run.py
  ```

## Terminals
Open a new terminal for each command.
```
ros2 launch navigation navigation.launch.py map:=arena
ros2 launch yolo_detector pose_estimation.launch.py
ros2 run demo_mission world_model_node
ros2 run demo_mission vlm_detector
ros2 run demo_mission skill_server --ros-args -p table_height:=0.165    # measured 16.5 cm
ros2 topic echo /world_model/items                                     # watch
```
Never call skills by hand while `mission_manager` is running.

## Arm calibration (do first, and again if the desk height changes)
Robot docked at a zone, skill_server + YOLO running, no mission:
```
python3 ~/ros2_ws/src/demo_mission/scripts/arm_calib.py
```
For levels 1, 2, 3 (stacks of 1/2/3 cubes) × 5 points: the gripper hovers open just wider than a cube near
the grasp height of the top cube; put the stack in, jog the height (u/d 2 mm, U/D 5 mm, o/c gripper) to where it
should grab, Enter (hands off) → the camera measures it. Saved to `config/arm_calib.yaml` (3D map: xyz incl. sag)
and used at once (replaces `reach_dr`). Commit the yaml.

## Steps
1. **Stop with nothing running**
   ```
   ros2 service call /skill/stop std_srvs/srv/Trigger {}
   ```
   Expect "nothing was running". Nothing moves.
2. **goto**
   ```
   ros2 service call /skill/goto interfaces/srv/SetString "{data: zone_1}"
   ```
   Expect the same result as before. The arm should end in the startup pose (500/765/15/220).
3. **Stop during goto.** Start `goto zone_2`, then call stop after about 2 s. The robot should halt within about 0.2 s, and goto should reply "stopped". Then run `goto zone_1` again.
4. **arm_default**
   ```
   ros2 service call /skill/arm_default interfaces/srv/SetString "{data: ''}"
   ```
   Expect "already in default pose" and no motion.
5. **scan_zone**, with one cube about 25 cm in front of the robot:
   ```
   ros2 service call /skill/scan_zone interfaces/srv/SetString "{data: ''}"
   ```
   - Watch the arm go through the look poses wide → far → near → near_left → near_right → default. It must not touch the body, the table or the floor.
   - Compare the cube's map x/y in `/world_model/items` with reality. Aim for less than 2 cm.
   - Repeat the scan and call stop in the middle of it. The arm should stop after its current move. Then run goto: the arm should return to default first.
6. **pick red**
   ```
   ros2 service call /skill/pick interfaces/srv/SetString "{data: red}"
   ```
   - Watch the close-up look, then the vertical descent. The fingertips should end about 1 cm above the support.
   - The gripper read should be about 514. If it misses (about 548), note the logged numbers.
7. **place_on zone_1**, then pick the cube again.
8. **Two-high stack.** Place red at about x = 0.25 m in front of the robot. Then `pick blue` → `place_on cube_red`. The release should happen about 8 mm above the red top, and blue's z in the world model should be about table + 0.045.
9. **Three-high stack.** `pick green` → `place_on cube_blue` (z about table + 0.075). Then check the refusals: `pick red` and `place_on cube_red` must both refuse.
10. **press_button.** Watch the close-up VLM refinement. The reply should say `top NN mm from depth`, which is the button top measured from the depth image; compare it with a ruler. The press goes **6 mm** below that top (`press_depth`). If the real button needs more travel to click, raise it a little at a time (`Manipulation(node, params={'press_depth': 0.009})`); never go deeper than the button's travel.
11. **Stop during pick.** The arm should freeze after its current move. Recover with `/skill/arm_default` or goto.

## Before demo day
- **Re-record all zones** (`zone_recorder`) once the arena is final. Give a good 2D Pose Estimate first and check the lidar points sit on the map walls: the recorder saves AMCL's pose.

## Watch throughout
- **Servo end-stop warnings:** there should be none.
- **RViz:** TF should follow the arm.
- **CPU:** check it while YOLO and the VLM are running.
- **Reach:** build towers at x ≈ 0.22–0.30 m from the robot centre. Beyond about 0.32 m the gripper tilts, which is risky for stacking.

## Known gaps
- The collision model knows only the floor and the robot body, not the table edge, the held cube or other items.
- `holding` is kept in memory only, so it is lost if skill_server restarts.
- The gripper "held" read has not been tried on the hardware yet.


## Hole box: first runs (written 2026-12-10, nothing below has run on the robot)
Setup: desk rotated, box (30 x 20 x 8 cm) flat on it, front face flush with the desk front, opening up.
Start navigation, YOLO (`ros2 launch yolo_detector pose_estimation.launch.py`) and `mission.launch.py`.

0. RE-RECORD the box zone with the box in place (`zone_recorder`, key 1/2/3, NOT the r key): robot square to the
   desk, body front about 2 cm from the desk front, centred on the opening. Reason (arm model, 2026-12-10): at box-top
   height the arm reaches the opening only when it is <= 0.32 m from the robot centre (docked like this: 0.28 m,
   tool tilted 30 deg; 4 cm further back: 40 deg and the lift above the box is out of reach).
1. `ros2 service call /skill/goto interfaces/srv/SetString "{data: zone_N}"` at the box zone.
   The answer should report a scan match (mm docking), not "back wall not visible".
2. `ros2 service call /skill/scan_zone interfaces/srv/SetString "{data: ''}"`.
   The box is believed ONLY when Gemini reports a `hole` in this scan: the answer must list a `hole`.
3. Put a cube on the normal part of a desk the robot can reach (or hand it one: `pick` needs to see it), then
   `ros2 service call /skill/pick interfaces/srv/SetString "{data: red}"` and
   `ros2 service call /skill/place_on interfaces/srv/SetString "{data: hole}"`.
   Keep a hand near Ctrl+C / `ros2 service call /skill/stop std_srvs/srv/Trigger`. Watch for, in order:
   - `[hole] opening 33 x 34 mm, ... cm from the expected spot` (if "hole not found": send the frame in
     `~/vlm_debug` or tell Claude the box colour; the finder needs the inside clearly darker than the top);
   - the cube put down on the box top beside the opening, gripped and released once;
   - `[hole] cube at (...), opening at (...): move (dx, dy) mm` (should be about 55 mm sideways);
   - the cube lowered into the opening and released.
4. Tell Claude how it ended: in, stuck on the rim (which side, how far off), or dropped beside.
   Knobs (PARAMS in `skills_impl.py`): `hole_stage_offset` 0.055, `hole_insert_depth` 0.014,
   `hole_desk_front_x` 0.185 (desk front from the robot centre), `hole_from_front` 0.10, `hole_size`.
   `hole_precise:=false` on the launch line goes back to the old simple drop.

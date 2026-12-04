# [EE405] Reinforcement Learning Lab – Team 5 – submission notes

**Result:** the policy goes straight down, closes the gripper on the cube and lifts it. It succeeded
in our last two consecutive runs on the robot (2026-11-27), once with the cube directly on the table
and once on a ~2 cm book.

## Files submitted

The zip mirrors the robot's folder layout. Copy `manipulation_experiment/` into
`~/ros2_ws/src/manipulation_experiment/` and `yolo_detector/` into `~/ros2_ws/src/yolo_detector/`,
then rebuild the detector package: `colcon build --packages-select yolo_detector`.

| File (in the zip) | Status |
|---|---|
| `manipulation_experiment/iql/results/models/actor.pth` | Trained actor (IQL, 30,000 iterations). `run_iql.py` loads this path |
| `manipulation_experiment/jetrover_gym/manipulation_env.py` | Modified: state, reward, workspace and grasp detection |
| `manipulation_experiment/run_iql.py` | Modified: small change (see below) |
| `manipulation_experiment/manipulation/kinematics.py` | Modified: `rot_weight` added to IK (as required) + optional posture step |
| `manipulation_experiment/collect_teleoperation_data.py` | Modified: small fixes (left/right keys, reset logging order) |
| `manipulation_experiment/teleop_gui.py` | **New:** GUI for collecting demonstrations (same data format) |
| `manipulation_experiment/train_iql.py` | **New:** training script used instead of `train_iql.ipynb` |
| `yolo_detector/yolo_detector/yolo_pose_node.py` | Modified: publishes `/yolo_detector/cube_pose` (as required) |
| `yolo_detector/yolo_detector/utils/yolo_pose.py` | Modified: rejects unreliable detections |

## Configuration values at a glance

| Setting | Value |
|---|---|
| `GRIPPER_THRESOLD` | 0.5 (unchanged) |
| `state_dim` / `action_dim` | 16 / 5 (`run_iql.py` reads `state_dim` from the env) |
| Workspace `EE_POS_LOWER` / `EE_POS_UPPER` | x 0.10–0.42, y −0.25–0.25, z 0.012–0.35 m |
| Grasp detection `GRASP_PULSE_HELD_MAX` | 531 (gripper servo reads ≈ 548 closed on nothing, ≈ 514 on the cube) |
| Success height `LIFT_Z` | 0.19 m (TCP z in the arm base frame) |
| Table height `FLOOR_Z` | 0.007 m (used to locate the cube) |
| Training | IQL, 30,000 iterations, expectile 0.7, temperature 3.0, tau 0.005, discount 0.99, batch 256 |

## How to reproduce our test setup

1. Place the blue cube directly on the table at the taped spot, directly below the gripper when the
   arm is in the reset pose ("look center": pulses 500, 360, 355, 90, 500).
   We tested both setups successfully on the robot:
   - cube directly on the table (our recommended setup);
   - cube on a ~2 cm book at the same spot (used while collecting the demonstrations).
2. Start, each in its own terminal:
   ```
   ros2 launch ros_robot_controller ros_robot_controller.launch.py
   ros2 launch peripherals depth_camera.launch.py
   ros2 launch yolo_detector pose_estimation.launch.py
   ```
3. Run the policy from `~/ros2_ws/src/manipulation_experiment`:
   ```
   python3 run_iql.py
   ```
   Expected behaviour: the arm goes straight down, closes the gripper on the cube, then lifts it to
   the top of the workspace (TCP z up to 0.35 m in the arm base frame), well above 17 cm from the floor.
   Occasionally, while lifting, a step is refused with
   `[Control failed] Too different pulses!` (an IK solution with a large joint jump). The policy
   repeats the same action and continues within a few steps; this happened 3 times in one of our
   successful runs.

## Data

8 teleoperation demonstrations, all with the cube at the same taped spot (following the lab tip
"same actions for same situation"): 9 × down (2 cm each), close gripper, 10 × up (2 cm each).
21 steps per episode. Collected with `teleop_gui.py` (same `.pkl` format as
`collect_teleoperation_data.py`).

## State (16-dim, `_get_observation`)

| Index | Meaning |
|---|---|
| 0–2 | TCP position xyz (arm base frame, m) |
| 3 | TCP pitch |
| 4 | Wrist angle (joint 5) |
| 5 | Gripper state (0 open / 1 closed) |
| 6–8 | Cube centre position xyz in base frame (last reliable estimate) |
| 9 | Cube yaw (not reliable; not needed for this task) |
| 10–12 | Cube minus TCP position |
| 13 | Cube known (detected at least once in the episode) |
| 14 | Cube visible (fresh detection in this step) |
| 15 | Grasped (gripper closed and stalled on the cube) |

`state_dim` is 16 in both `manipulation_env.py` and `run_iql.py` (`run_iql.py` reads `env.state_dim`).

**Cube position:** the camera ray to the detected cube is intersected with the cube's top-face plane
(`FLOOR_Z + CUBE_SIZE`). The PnP depth of the 3 cm cube was too noisy, so only its direction is used.
Detections touching the image border, closer than 8 cm, or with more than 3 px reprojection error are
ignored (`yolo_pose.py`). While the cube is held, it is assumed to move with the TCP.

**Grasped:** after closing, the gripper servo position is read. It reads about 548 when closed on
nothing and about 514 when closed on the cube, so "holding" means a reading below 531
(`GRASP_PULSE_HELD_MAX`).

## Reward (`step` → `_compute_reward`)

- **Reach:** `1 - tanh(10 · |cube - TCP|)` while the cube is known. -0.5 if the cube has never been
  seen; -0.25 for closing the gripper while not holding the cube.
- **Grasp:** +1 while grasped.
- **Lift:** up to +2, proportional to the TCP height between the lowest workspace height and
  `LIFT_Z` = 0.19 m.
- **Success:** +10 while grasped with the TCP at or above `LIFT_Z`.
- **Infeasible action** (IK failure or too large a joint jump): -0.5.

## Other modifications in `manipulation_env.py`

- **Workspace** (`EE_POS_LOWER/UPPER`): x 0.10–0.42, y ±0.25, z 0.012–0.35 m. The demonstrations
  only move along z.
- **Action space:** y enabled (`low/high` = ±1). Our demonstrations never use y.
- **`HOLD_TILT`:** after position-only IK, joints 1–4 make a small null-space step toward the
  reset-pose gripper tilt, so both elbows are used. The step is capped at 0.06 rad.
- **Camera timing:** before each observation, the env waits up to 0.3 s for a camera frame taken after
  the arm has settled.

## `run_iql.py` change

Before handing control to the policy, `run_iql.py` waits (with zero actions, so the arm does not move)
for up to 5 steps until the cube has been detected. Without a detection it exits. Otherwise it is the
original script: 100 policy steps, `MODEL_PATH = "iql/results/models/actor.pth"`.

## Training (`train_iql.py`)

Same IQL code and hyperparameters as `train_iql.ipynb`: expectile 0.7, temperature 3.0, tau 0.005,
discount 0.99, batch 256, actor 256×3. We trained 30,000 iterations. Two differences from
`iql/utils.py ReplayBuffer`:

1. **Transitions are built as `(s_{t-1}, a_t, s_t, r_t)`.** `collect_teleoperation_data.py` stores
   each action together with the observation after the action. `ReplayBuffer` pairs `data[t].state`
   with `data[t].action`, i.e. one step late. With that pairing the policy never sees the state in
   which the gripper should close.
2. **Steps where the demonstrator opens or closes the gripper are sampled 10× more often.** There are
   only a few such steps per episode, and without this the actor averages the close decision away.

**Why 30,000 iterations instead of the recommended 500,000:** our 8 demonstrations are nearly
identical, so training converges early. From about 2,000 iterations the actor reproduces the
demonstrated move direction and every gripper close decision 100% of the time. From about 18,000
iterations the actor loss is ≈ 0 and V/Q are stable (≈ 44.5); the critic loss keeps slowly decreasing
(0.50 at 24,000). Further training would not change the behaviour.

Run with: `python3 train_iql.py --iters 30000`.

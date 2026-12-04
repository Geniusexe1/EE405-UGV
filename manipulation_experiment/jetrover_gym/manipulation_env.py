import sys
from time import sleep, monotonic
from math import pi

import cv2
from gymnasium import Env, spaces
import numpy as np
import rclpy
from rclpy import ok as ros_ok
from rclpy import spin_once
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation
from ros_robot_controller_msgs.srv import GetBusServoState
from ros_robot_controller_msgs.msg import GetBusServoCmd

from jetrover_gym.manipulation_node import ManipulationNode
from jetrover_gym.utils import T_to_xyz_rpy, xyz_rpy_to_T

from manipulation.utils.kinematics_utils import pulse2angle, angle2pulse
from manipulation.kinematics import forward_kinematics, inverse_kinematics, nullspace_tilt_step

GRIPPER_PULSE_MIN = 120
GRIPPER_PULSE_MAX = 550
GRIPPER_THRESOLD = 0.5
WRIST_MAX = pi / 4
# TCP workspace box in base frame [m]. Derived from a hand-guided sweep (measure_workspace.py,
# 2026-11-27): physical reach x -0.11..0.41, y -0.37..0.37, z -0.02 (floor contact)..0.65.
# Box in front of the robot, 1 cm above floor contact, close to the measured reach. Not every
# point in the box is reachable (e.g. far + low corners); such moves are refused by the IK-error
# and delta_pulse_max checks in _control(), which keeps the arm safe at the edges.
# z min: gripper tips touch the table at TCP z ~ 0.007 (measured 2026-11-27: TCP z 0.020 with tips
# 13 mm above the table) -> keep 5 mm clearance.
EE_POS_LOWER = np.array([0.10, -0.25, 0.012], dtype=np.float32)
EE_POS_UPPER = np.array([0.42,  0.25,  0.35], dtype=np.float32)

# IK posture: after position-only IK, joints 1-4 are moved inside the null space of the gripper
# position (gripper stays put) toward the reset-pose gripper tilt. This makes forward/backward moves
# use the shoulder and BOTH elbows together instead of mostly one. Capped per step -> no joint jumps.
HOLD_TILT = True
TILT_STEP_MAX = 0.06            # [rad] max joint change per step from the posture correction

# Task (pick up cube) constants
GRIPPER_SERVO_ID = 10
CUBE_SIZE = 0.03                # [m] edge length of the cube (matches yolo_pose.py)
# Table height in the base frame (where the gripper tips touch it), measured 2026-11-27: TCP z 0.020
# with tips 13 mm above the table -> 0.007 (assumes the TCP frame sits at the fingertips). Used to
# locate the (not yet grasped) cube by intersecting the camera ray with the cube's top-face plane,
# instead of trusting the PnP depth of a 3 cm cube.
FLOOR_Z = 0.007
USE_FLOOR_PLANE = True
GRASP_DIST = 0.035              # [m] TCP-cube distance regarded as "cube between fingers"
GRASP_PULSE_MARGIN = 40         # closed gripper must be at least this far above MIN to count as holding
# Calibrated 2026-11-27: closed on nothing reads 548, closed on the cube reads 513-514.
# Holding = closed gripper stalls below the midpoint.
GRASP_PULSE_HELD_MAX = 531
LIFT_Z = 0.19                   # [m] TCP height (base frame) at which a held cube counts as lifted.
                                # Grading: cube > 17 cm above the floor; floor ~ z 0.007 -> 0.19 with margin
CUBE_MSG_LATENCY = 0.1          # [s] detection pipeline latency; older messages may be motion-blurred
CUBE_WAIT_TIMEOUT = 0.3         # [s] max time to wait for a fresh cube detection per observation

# State vector layout (index -> meaning)
#  0-2 : EE (TCP) position xyz in base frame
#  3   : EE pitch
#  4   : wrist angle (joint 5)
#  5   : gripper state (0 = open, 1 = close)
#  6-8 : cube center position xyz in base frame (last known)
#  9   : cube yaw in base frame, wrapped to [-pi/4, pi/4) (cube is 90-deg symmetric)
#  10-12: cube - EE position (relative vector)
#  13  : cube known (detected at least once in this episode)
#  14  : cube visible (fresh detection at this step)
#  15  : grasped (gripper closed on the cube)
STATE_DIM = 16

INIT_JOINT_PULSES = {
    'init': np.array([500, 765, 15, 220, 500], dtype=np.int64),
    'look center': np.array([500, 360, 355, 90, 500], dtype=np.int64)
}
INIT_JOINT_PULSE = INIT_JOINT_PULSES['look center']

class JetRoverManipulationEnv(Env):
    """Hiwonder JetRover manipulation environment backed by ROS 2 and IK."""

    def __init__(self,
                 name='jetrover_manipulation',
                 max_episode_steps=100,
                 debug=False,
                 ik_error_threshold=0.01,
                 delta_pulse_max=60,
                 pos_scale=0.05,
                 rot_scale=0.5,
                 control_duration=1.0,
                 sleep_duration=0.5
                 ):
        """Initialize the environment.

        Args:
            name: name of the node to be used.
            max_episode_steps: max step after which the environment will be terminated.
            debug: if true, verbose output will be printed.
            ik_error_threshold: threshold to determine if IK solver succeeded.
            delta_pulse_max: max delta pulse to be applied in each step.
            pos_scale: scaling factor for delta position.
            rot_scale: scaling factor for delta rotation.
        """
        self._max_episode_steps = max_episode_steps
        self._debug = debug
        self._ik_error_threshold = ik_error_threshold
        self._delta_pulse_max = delta_pulse_max
        self._pos_scale = pos_scale
        self._rot_scale = rot_scale
        self._control_duration = control_duration
        self._sleep_duration = sleep_duration

        self._node = ManipulationNode(name)

        # Gripper tilt (angle of the TCP z-axis from straight down, leaning outward) at the reset pose
        a0 = np.asarray(forward_kinematics(pulse2angle(INIT_JOINT_PULSE).astype(np.float32), 'tcp'))[:3, 2]
        self._approach_tilt = float(np.arctan2(np.hypot(a0[0], a0[1]), -a0[2]))
        self._gripper_pulse = GRIPPER_PULSE_MIN

        self.observation_space = spaces.Dict()
        # Set your observation space
        self.state_dim = STATE_DIM
        self.observation_space['state'] = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.global_step = 0

        # EE delta_pos (xyz), delta_wrist, and gripper_state (open/close)
        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1, -1, 0], np.float32),   # y enabled (was fixed to 0)
            high=np.array([1, 1, 1, 1, 1], np.float32),
            shape=(5,),
            dtype=np.float32
        ) 
        
       	# Variables to store the latest cube pose
        self._cube_pos = np.zeros(3, dtype=np.float32)
        self._cube_rpy = np.zeros(3, dtype=np.float32)
        self._cube_msg_time = -np.inf
        self._settle_time = -np.inf     # time after which camera frames are taken from a still arm
        self._reset_task_state()

        # Subscriber for Cube Pose
        self._node.create_subscription(
            Pose, 
            '/yolo_detector/cube_pose', 
            self._cube_pose_callback, 
            10
        )
        
    def _cube_pose_callback(self, msg):
        """Callback to update cube pose asynchronously."""
        # if self._cube_pos.any() and self._cube_rpy.any():
        #     return

        self._cube_pos = np.array([msg.position.x, msg.position.y, msg.position.z])
        quat = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]
        self._cube_rpy = Rotation.from_quat(quat).as_euler('xyz')
        self._cube_msg_time = monotonic()

    def _reset_task_state(self):
        """Reset per-episode task variables (cube estimate in base frame, grasp flag)."""
        self._cube_pos_base = np.zeros(3, dtype=np.float32)
        self._cube_yaw_base = 0.0
        self._cube_known = False
        self._grasped = False
        self._last_state = None

    def _wait_for_fresh_cube(self):
        """Process ROS callbacks until a cube detection taken from a still arm arrives (or timeout).

        Returns:
            True if a fresh detection is available.
        """
        deadline = monotonic() + CUBE_WAIT_TIMEOUT
        while self._cube_msg_time < self._settle_time and monotonic() < deadline:
            spin_once(self._node, timeout_sec=0.02)
        return self._cube_msg_time >= self._settle_time

    def _read_gripper_pulse(self):
        """Read the measured gripper servo pulse. Returns None if it can't be read."""
        try:
            req = GetBusServoState.Request()
            cmd = GetBusServoCmd()
            cmd.id = GRIPPER_SERVO_ID
            cmd.get_position = 1
            req.cmd.append(cmd)
            future = self._node.servo_client.call_async(req)
            rclpy.spin_until_future_complete(self._node, future, timeout_sec=0.5)
            res = future.result()
            if res is None or len(res.state) == 0:
                return None
            return float(res.state[0].position[0])
        except Exception:
            return None

    def _update_cube_in_base(self, joint_angles):
        """Convert the latest camera-frame cube pose to the robot base frame."""
        T_base_cam = np.asarray(forward_kinematics(joint_angles, 'cam'), dtype=np.float64)

        T_cam_face = np.eye(4)
        T_cam_face[:3, :3] = Rotation.from_euler('xyz', self._cube_rpy).as_matrix()
        T_cam_face[:3, 3] = self._cube_pos
        # The detected keypoints lie on the top face; the face's z axis points out of the cube.
        T_face_center = np.eye(4)
        T_face_center[2, 3] = -CUBE_SIZE / 2

        T_base_cube = T_base_cam @ T_cam_face @ T_face_center
        if USE_FLOOR_PLANE:
            # Only the DIRECTION to the top-face centre is trusted (accurate); its PnP depth is not.
            # Intersect that camera ray with the top-face plane z = FLOOR_Z + CUBE_SIZE.
            ray = T_base_cam[:3, :3] @ (self._cube_pos / np.linalg.norm(self._cube_pos))
            origin = T_base_cam[:3, 3]
            top_z = FLOOR_Z + CUBE_SIZE
            if ray[2] < -0.1:      # camera looks down enough for a stable intersection
                face = origin + ray * (top_z - origin[2]) / ray[2]
                T_base_cube[:3, 3] = face - np.array([0.0, 0.0, CUBE_SIZE / 2])
        R = T_base_cube[:3, :3]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        # Cube is symmetric under 90-deg rotation -> wrap yaw to [-pi/4, pi/4)
        yaw = (yaw + pi / 4) % (pi / 2) - pi / 4

        self._cube_pos_base = T_base_cube[:3, 3].astype(np.float32)
        self._cube_yaw_base = float(yaw)
        self._cube_known = True

    def _update_grasp(self, ee_pos, gripper_closed):
        """Decide whether the cube is held by the gripper.

        Primary signal: closed gripper servo stalls before reaching GRIPPER_PULSE_MAX.
        Fallback (servo not readable): gripper closed while the cube was between the fingers.
        """
        if not gripper_closed:
            self._grasped = False
            return

        measured = self._read_gripper_pulse()
        if measured is not None:
            self._grasped = (GRIPPER_PULSE_MIN + GRASP_PULSE_MARGIN
                             < measured < GRASP_PULSE_HELD_MAX)
        elif not self._grasped:
            near = self._cube_known and np.linalg.norm(self._cube_pos_base - ee_pos) < GRASP_DIST
            self._grasped = bool(near)

    def _get_observation(self):
        """Get observation of the state

        Returns:
            obs: dict with 'state' (see STATE layout at the top of this file):
                EE position (xyz), pitch, wrist, gripper_state (open/close),
                cube position/yaw (base frame), cube - EE, cube_known, cube_visible, grasped
        """
        # Process incoming ROS 2 messages (Cube Pose); wait briefly for a detection from a still arm
        cube_visible = self._wait_for_fresh_cube()

        obs = {}

        obs_state = []

        joint_pulses = self._node.get_joint_positions_pulse()
        joint_angles = pulse2angle(joint_pulses)
        transform_matrix = forward_kinematics(joint_angles, 'tcp')
        pos, rpy = T_to_xyz_rpy(transform_matrix)
        pos = np.asarray(pos, dtype=np.float32)
        rpy = np.asarray(rpy, dtype=np.float32)

        gripper_state = (self._gripper_pulse - GRIPPER_PULSE_MIN) / (GRIPPER_PULSE_MAX - GRIPPER_PULSE_MIN)
        gripper_closed = gripper_state > GRIPPER_THRESOLD

        # Cube pose in the base frame. While held, the camera view is unreliable (occlusion),
        # so the cube is assumed to move with the TCP.
        self._update_grasp(pos, gripper_closed)
        if self._grasped and self._cube_known:
            self._cube_pos_base = pos.copy()
        elif cube_visible:
            self._update_cube_in_base(joint_angles)

        rel_pos = self._cube_pos_base - pos if self._cube_known else np.zeros(3, dtype=np.float32)

        obs_state.extend(pos.tolist())                      # 0-2
        obs_state.append(float(rpy[1]))                     # 3  pitch
        obs_state.append(float(joint_angles[4]))            # 4  wrist
        obs_state.append(float(gripper_state))              # 5  gripper
        obs_state.extend(self._cube_pos_base.tolist())      # 6-8
        obs_state.append(self._cube_yaw_base)               # 9
        obs_state.extend(rel_pos.tolist())                  # 10-12
        obs_state.append(float(self._cube_known))           # 13
        obs_state.append(float(cube_visible))               # 14
        obs_state.append(float(self._grasped))              # 15

        obs['state'] = np.asarray(obs_state, dtype=np.float32)
        assert obs['state'].shape[0] == self.state_dim
        self._last_state = obs['state']

        return obs

    def _compute_reward(self, state, action_success):
        """Shaped reward for picking up the cube (reach -> grasp -> lift).

        Returns:
            reward, success
        """
        ee_pos = state[0:3]
        gripper_closed = state[5] > GRIPPER_THRESOLD
        rel_pos = state[10:13]
        cube_known = state[13] > 0.5
        grasped = state[15] > 0.5

        reward = 0.0

        # 1) Reaching: approach the cube (in [0, 1])
        if cube_known:
            dist = float(np.linalg.norm(rel_pos))
            reward += 1.0 - np.tanh(10.0 * dist)
            # Keep the gripper open while approaching; closing on nothing is discouraged
            if gripper_closed and not grasped:
                reward -= 0.25
        else:
            # Cube not seen yet: encourage keeping it in view
            reward -= 0.5

        # 2) Grasping
        if grasped:
            reward += 1.0
            # 3) Lifting: progress from the lowest workspace height to LIFT_Z (in [0, 2])
            lift = (ee_pos[2] - EE_POS_LOWER[2]) / (LIFT_Z - EE_POS_LOWER[2])
            reward += 2.0 * float(np.clip(lift, 0.0, 1.0))

        # 4) Success bonus
        success = bool(grasped and ee_pos[2] >= LIFT_Z)
        if success:
            reward += 10.0

        # Penalize infeasible actions (IK failure / too large motion)
        if not action_success:
            reward -= 0.5

        return float(reward), success

    def _bounded_ee_pos(self, pos: np.ndarray) -> np.ndarray:
        """Limit the position of the end-effector to be within the workspace.

        Args:
            pos: end-effector position

        Returns:
            pos: end-effector position
        """
        return np.clip(pos, EE_POS_LOWER, EE_POS_UPPER)

    def _approach_dir(self, target_pos: np.ndarray) -> np.ndarray:
        """Desired TCP z-axis: reset-pose tilt from straight down, leaning away from the base."""
        r = np.asarray(target_pos[:2], dtype=np.float64)
        n = np.linalg.norm(r)
        u = r / n if n > 1e-6 else np.array([1.0, 0.0])
        t = self._approach_tilt
        return np.array([np.sin(t) * u[0], np.sin(t) * u[1], -np.cos(t)], dtype=np.float32)

    def _control(self, action: np.ndarray) -> bool:
        """Apply a delta action by solving IK and sending commands.

        Args:
            action: EE delta_position (xyz), delta_wrist, and gripper_state (open/close)

        Returns:
            result: True if success to apply the action
        """
        # Get xyz and rpy using forward kinematics 
        joint_pulses = self._node.get_joint_positions_pulse()
        joint_angles = pulse2angle(joint_pulses)
        joint_angles = joint_angles.astype(np.float32)
        transform_matrix = forward_kinematics(joint_angles, 'tcp')
        pos, rpy = T_to_xyz_rpy(transform_matrix)

        # Calculate delta xyz and rpy
        delta_pos = action[:3] * self._pos_scale
        delta_joint5 = action[3] * self._rot_scale
        gripper_action = action[4]

        # Get values using inverse kinematics
        target_pos = self.target_pos + delta_pos
        target_pos = self._bounded_ee_pos(target_pos)
        target_rpy = self.target_rpy
        
        target_transform_matrix = xyz_rpy_to_T(target_pos, target_rpy)
        res = inverse_kinematics(joint_angles, target_transform_matrix, rot_weight=0.0)
        if res is not None and HOLD_TILT:
            q_post = nullspace_tilt_step(res["sol"], self._approach_dir(target_pos), TILT_STEP_MAX)
            res_post = inverse_kinematics(q_post, target_transform_matrix, rot_weight=0.0)
            if (res_post is not None and res_post["pos_error"] <= res["pos_error"] + 1e-3
                    and np.max(np.abs(res_post["sol"][:4] - res["sol"][:4])) <= 2 * TILT_STEP_MAX):
                res = res_post
        if res is None:
            print("[Control failed] No IK solution!")
            return False
        ik_error = res["pos_error"]

        if ik_error > self._ik_error_threshold:
            print(f"[Control failed] No IK solution!: error = {res['pos_error']}")
            return False

        sol = res["sol"].astype(np.float32)
        sol[4] = joint_angles[4] + delta_joint5
        sol[4] = np.clip(sol[4], -WRIST_MAX, WRIST_MAX)

        target_joint_pulses = angle2pulse(sol)
        target_joint_pulses = target_joint_pulses.astype(np.int64)

        if np.any(target_joint_pulses < 0):
            print("[Control failed] Target has negative pulses!")
            return False

        delta_joint_pulses = np.abs(target_joint_pulses - joint_pulses)
        if np.any(delta_joint_pulses[:-1] >= self._delta_pulse_max):
            print(f"[Control failed] Too different pulses! _delta_pulse_max = {self._delta_pulse_max}")
            print(f"[Control failed] delta_joint_pulses: {delta_joint_pulses}")
            return False

        self.target_pos = target_pos
        self.target_rpy = target_rpy

        # Change servos
        self._node.set_joint_positions_pulse(target_joint_pulses, self._control_duration)

        # Gripper
        # gripper_action: 0 = open, 1 = close
        # Interpolate the gripper pulse
        # target_gripper_pulse = int(GRIPPER_PULSE_MIN + gripper_action * (GRIPPER_PULSE_MAX - GRIPPER_PULSE_MIN))
        # Descretize the gripper pulse
        target_gripper_pulse = GRIPPER_PULSE_MAX if gripper_action > GRIPPER_THRESOLD else GRIPPER_PULSE_MIN
        self._node._set_position_pulse([(10, target_gripper_pulse)], self._control_duration)
        self._gripper_pulse = target_gripper_pulse

        # Camera frames received after this time come from a settled arm
        self._settle_time = monotonic() + self._control_duration + CUBE_MSG_LATENCY

        sleep(self._control_duration + self._sleep_duration)

        if self._debug:
            print("==================")
            print(f"[Debug] Previous pulses: {joint_pulses}")
            print(f"[Debug] Target pulses: {target_joint_pulses}")
            print(f"[Debug] Target xyz, rpy: {self.target_pos}, {self.target_rpy}")
            print(f"[Debug] action: {action}")
        return True
    
    def reset(self, seed=None, options=None):
        """Reset the robot to initial position."""
        super().reset(seed=seed)

        if self._debug:
            print("[Debug] Reset")
        target_joint_pulses = INIT_JOINT_PULSE
        self._node.set_joint_positions_pulse(target_joint_pulses, self._control_duration)
        self._node._set_position_pulse([(10, GRIPPER_PULSE_MIN)], self._control_duration)
        self._gripper_pulse = GRIPPER_PULSE_MIN
        self._settle_time = monotonic() + self._control_duration + CUBE_MSG_LATENCY
        sleep(self._control_duration)
        
        joint_pulses = self._node.get_joint_positions_pulse()
        transform_matrix = forward_kinematics(pulse2angle(joint_pulses), 'tcp')
        pos, rpy = T_to_xyz_rpy(transform_matrix)
        self.target_pos = pos
        self.target_rpy = rpy

       	# Variables to store the latest cube pose
        self._cube_pos = np.zeros(3, dtype=np.float32)
        self._cube_rpy = np.zeros(3, dtype=np.float32)
        self._cube_msg_time = -np.inf
        self._reset_task_state()
        
        self.global_step = 0
        obs = self._get_observation()
        info = dict()
        return obs, info

    def step(self, action: np.ndarray):
        """Advance the environment by one step.

        Args:
            action: EE delta_position (xyz), delta_wrist, and gripper_state (open/close)
        """
        action_success = self._control(action)
        self.global_step += 1

        obs = self._get_observation()

        # Design your reward
        reward, success = self._compute_reward(obs['state'], action_success)

        if self._debug:
            print(f"[Debug] State: {np.round(obs['state'], 3)}")
            print(f"[Debug] Reward: {reward} (success: {success})")

        terminated = success
        truncated = self.global_step >= self._max_episode_steps
        info = {
            'action_success': action_success,
            'success': success,
        }
        return obs, reward, terminated, truncated, info

    def close(self):
        if ros_ok():
            rclpy.shutdown()


if __name__ == "__main__":
    rclpy.init()
    env = JetRoverManipulationEnv(debug=True)

    obs, info = env.reset()
    breakpoint()
    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
    env.close()

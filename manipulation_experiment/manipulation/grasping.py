import os
import time
import cv2
import rclpy
import numpy as np

from .kinematics import *
from .utils.kinematics_utils import *
from .utils.grasping_base import GraspingNodeBase
from .marker_detector import MarkerDetectionResult


class GraspingNode(GraspingNodeBase):
    def __init__(self, name):
        super().__init__(name)
        self.running = True
        
        self.last_q = None
        self.grasping = False
        self.grasp_targets = []

        #####
        ## TODO : Define custom class variables, if needed.

        # Observation pose (= 'garbage_pick_init' action group): camera looks almost straight down at x ~ 0.27 m
        self.q_observe = pulse2angle(np.array([500, 500, 125, 165, 500]))
        self.block_size = 0.028         # [m] edge length of the cube; marker is on the top face
        self.approach_dist = 0.06       # [m] pre-grasp offset along the tool axis
        self.lift_height = 0.08         # [m] how far to lift the block after closing the gripper
        self.min_grasp_z = 0.01         # [m] never send the TCP lower than this (floor)
        self.detect_timeout = 3.0       # [s] how long to look for the marker
        self.num_detections = 5         # detections averaged per pose estimate
        self.tilts = np.deg2rad([0, 15, 30, 45])  # tool tilts tried (outward from vertical) if top-down is unreachable
        self.stack_xy = None            # [m] world (x, y) of the stack, set at the first place
        self.stack_offset = np.array([0.0, 0.02])  # [m] first block goes this far from where it was picked (+y = left)
        self.last_grasp_xy = None       # [m] world (x, y) of the most recently grasped block
        self.place_clearance = 0.003    # [m] release this far above the block's resting height
        self.stack_count = 0            # blocks already on the stack

        # Measured camera mount: the TCP (closed-gripper tip) sits at (0, 0.05, 0.06) m in the camera frame.
        # Camera is fixed to the joint-4 link, so build T_joint4_cam from that measurement (URDF rotation kept).
        urdf = get_urdf()
        self.p_cam_tcp = np.array([0.0, 0.01, 0.04])
        p_j4_tcp = (urdf["T_joint4_joint_5"] @ urdf["T_joint5_TCP_offset"])[:3, 3]  # joint 5 rotates about its z -> unaffected
        self.T_j4_cam = urdf["T_joint4_cam_offset"].copy()
        self.T_j4_cam[:3, 3] = p_j4_tcp - self.T_j4_cam[:3, :3] @ self.p_cam_tcp

        #####

    ### Utility functions for controlling the robot arm and gripper
    ### DO NOT MODIFY THESE FUNCTIONS

    def gripper_close(self, duration=1.5):
        '''
        Close the gripper.
        '''
        self._set_position_pulse([(10, 550)], duration)

    def gripper_open(self, duration=1.5):
        '''
        Open the gripper.
        '''
        self._set_position_pulse([(10, 100)], duration)

    def get_joint_positions(self):
        '''
        Returns: current joint positions in "radians" as a numpy array
        '''
        q = self.get_joint_positions_pulse() # Base function method
        return pulse2angle(q)
    
    def set_joint_positions(self, q, duration):
        '''
        q: "radians", list or numpy array of joint angles
        duration: time to move in seconds
        '''
        pulse = angle2pulse(q)
        self.set_joint_positions_pulse(pulse, duration) # Base function method

    def get_detected_markers(self):
        rclpy.spin_once(self, timeout_sec=0.01)
        if self.image is not None:
            detected_markers = self.marker_detector.detect_markers_with_pose(self.image)
            self.image = None
        else:
            detected_markers = {}
        return detected_markers

    #########################################################################################################################
    ## TODO : Implement the following functions to complete the grasping functionality.

    def get_block_pose(self, 
        detection_result : MarkerDetectionResult, 
    ):
        """
            Calculate the block's pose in the world coordinate frame 
            given the marker's rotation and translation vectors.
            Returns a 4x4 transformation matrix representing the block's pose.
        """
        ######
        ## TODO : Implement this function to compute the block's pose, given the marker's rvec and tvec.

        # marker pose in the camera frame
        T_cam_marker = np.eye(4)
        T_cam_marker[:3, :3] = cv2.Rodrigues(np.asarray(detection_result.rvec, dtype=float))[0]
        T_cam_marker[:3, 3] = np.asarray(detection_result.tvec, dtype=float).reshape(3)

        # camera pose in the world frame at the configuration the image was taken
        q = self.last_q if self.last_q is not None else self.get_joint_positions()
        T_world_cam = np.asarray(forward_kinematics(q, target="j4")) @ self.T_j4_cam

        # marker z points out of the top face -> block center is half an edge below the marker
        T_marker_block = np.eye(4)
        T_marker_block[2, 3] = -self.block_size / 2
        T_block = T_world_cam @ T_cam_marker @ T_marker_block

        ######

        return T_block

    def grasp(self, target_marker_id: int | str) -> bool:
        """
            Execute grasping action for the object with the specified marker ID.
            If target_marker_id is a string, it should map to a predefined marker ID.
            Returns True if successful, False otherwise.
        """
        ######
        ## TODO : Implement this function to perform the complete grasping sequence.
        is_success = False

        if isinstance(target_marker_id, str):
            if target_marker_id not in self.marker_ids:
                print(f"Unknown target name: {target_marker_id}")
                return False
            target_marker_id = self.marker_ids[target_marker_id]

        # 1. look at the workspace
        self.gripper_open()
        self._move(self.q_observe, 2.0)

        # 2. locate the block
        T_block = self._locate_block(target_marker_id)
        if T_block is None:
            print(f"Marker {target_marker_id} not found.")
            return False
        p_block = T_block[:3, 3].copy()
        p_block[2] = max(p_block[2], self.min_grasp_z)
        print(f"Block {target_marker_id} at {np.round(p_block, 3)}")

        # 3. plan pre-grasp / grasp / lift
        plan = self._plan_grasp(p_block, T_block[:3, :3])
        if plan is None:
            print(f"No IK solution for block {target_marker_id}.")
            return False
        q_pre, q_grasp, q_lift = plan

        # 4. execute
        self._move(q_pre, 2.0)
        self._move(q_grasp, 1.5)
        self.gripper_close()
        time.sleep(1.5)
        self._move(q_lift, 1.5)
        self.grasping = True
        self.last_grasp_xy = p_block[:2].copy()
        is_success = True

        ######
        return is_success

    def place(self, action_name) -> bool:
        """
            Execute placing action given an action name.
            You may utilize predefined action groups if available.
        """

        ######
        ## TODO : Implement this function to perform the placing action.
        ## You may utilize predefined action groups if available.

        is_success = False

        if not self.grasping:
            print("Not holding a block, nothing to place.")
            return False

        # block center when resting on top of the current stack
        z = self.stack_count * self.block_size + self.block_size / 2 + self.place_clearance
        if self.stack_xy is None:
            self.stack_xy = self.last_grasp_xy + self.stack_offset
            print(f"Stack spot: {np.round(self.stack_xy, 3)}")
        p_place = np.array([*self.stack_xy, z])
        j1_xy = get_urdf()["T_base_joint_1"][:2, 3]
        phi = np.arctan2(p_place[1] - j1_xy[1], p_place[0] - j1_xy[0])

        # same planner as grasping: approach along the tool axis, place, retreat straight up
        plan = self._plan_grasp(p_place, self._rot_z(phi))
        if plan is None:
            print(f"No IK solution for place '{action_name}' at {np.round(p_place, 3)}.")
            return False
        q_pre, q_place, q_retreat = plan

        print(f"Placing '{action_name}' as stack level {self.stack_count + 1}")
        self._move(q_pre, 2.0)
        self._move(q_place, 1.5)
        self.gripper_open()
        time.sleep(1.5)
        self._move(q_retreat, 1.5)
        self.grasping = False
        self.stack_count += 1
        self._move(self.q_observe, 2.0)
        is_success = True

        ######
        return is_success

    #########################################################################################################################
    ## Helpers

    def _move(self, q, duration):
        self.set_joint_positions(q, duration)
        time.sleep(duration + 0.2)
        self.last_q = np.asarray(q, dtype=float)

    def _locate_block(self, marker_id):
        '''
        Average several detections of the marker taken at the current (static) arm pose.
        Returns the block's 4x4 pose in the world frame, or None.
        '''
        time.sleep(0.5)  # let the arm settle
        self.last_q = self.get_joint_positions()
        self.image = None  # drop frames captured while moving

        poses = []
        start = time.time()
        while time.time() - start < self.detect_timeout and len(poses) < self.num_detections:
            markers = self.get_detected_markers()
            if marker_id in markers:
                poses.append(self.get_block_pose(markers[marker_id]))
        if not poses:
            return None

        T = poses[len(poses) // 2].copy()
        T[:3, 3] = np.median([P[:3, 3] for P in poses], axis=0)
        return T

    @staticmethod
    def _rot_z(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    @staticmethod
    def _rot_y(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def _plan_grasp(self, p_block, R_block, tilts=None):
        '''
        Find joint configurations for pre-grasp, grasp and lift.
        The tool points down (tilted outward if needed) and its yaw is aligned with the block's faces.
        Returns (q_pre, q_grasp, q_lift) or None.
        '''
        j1_xy = get_urdf()["T_base_joint_1"][:2, 3]
        phi = np.arctan2(p_block[1] - j1_xy[1], p_block[0] - j1_xy[0])  # arm azimuth

        # cube is symmetric every 90 deg: pick the face direction closest to the arm azimuth (smallest wrist turn)
        psi = np.arctan2(R_block[1, 0], R_block[0, 0])
        d = (psi - phi + np.pi / 4) % (np.pi / 2) - np.pi / 4
        theta = phi + d

        seed = self.last_q if self.last_q is not None else self.q_observe
        for tilt in (self.tilts if tilts is None else tilts):
            # R = Rz(phi) Ry(-tilt) Ry(pi) Rz(phi - theta): tool z down, leaning outward by tilt, fingers at yaw theta
            R = self._rot_z(phi) @ self._rot_y(-tilt) @ self._rot_y(np.pi) @ self._rot_z(phi - theta)

            def pose(p):
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, p
                return T

            p_pre = p_block - self.approach_dist * R[:, 2]
            p_lift = p_block + np.array([0., 0., self.lift_height])

            sol_pre = inverse_kinematics(seed, pose(p_pre))
            if sol_pre is None:
                continue
            sol_grasp = inverse_kinematics(sol_pre["sol"], pose(p_block))
            if sol_grasp is None:
                continue
            sol_lift = inverse_kinematics(sol_grasp["sol"], pose(p_lift))
            if sol_lift is None:
                continue
            print(f"Grasp planned with tilt {np.rad2deg(tilt):.0f} deg")
            return sol_pre["sol"], sol_grasp["sol"], sol_lift["sol"]
        return None
"""Manipulation / perception skills for skill_server (owner: Member B).

    from demo_mission.skills_impl import Manipulation
    manip = Manipulation(node)                       # node = running skill_server (MultiThreadedExecutor)
    ok, msg = manip.scan_zone('', zone='zone_1')
    ok, msg = manip.pick('red', zone='zone_1')
    ok, msg = manip.place_on('cube_blue' | 'hole' | 'next_to:horse' | 'zone_2', zone='zone_1')
    ok, msg = manip.press_button('', zone='zone_1')
    ok, msg = manip.arm_default()
    manip.abort.set()                                # running skill fails at its next step ("aborted")

skill_server shares ONE abort Event with Manipulation (``manip.abort``): /skill/stop sets it, the next skill
call clears it. A set abort never moves the arm; it only stops further commands.

Every method returns (success: bool, message: str) and never raises on expected failures. Nothing moves
until the whole motion (all IK solutions + collision checks) has been planned.

Inputs
  /yolo_detector/cubes      std_msgs/String JSON [{"color","x","y","z","conf","frame","stamp"}] (camera frame)
  /yolo_detector/cube_pose  geometry_msgs/Pose (fallback: first cube only, no colour, optical frame)
  /world_model/items        std_msgs/String JSON (latched)
  /controller_manager/joint_states, /ros_robot_controller/bus_servo/get_state (gripper read)
  TF map <- base_footprint
Outputs
  /servo_controller         servo_controller_msgs/ServosPosition (pulse units)
  /world_model/detections   std_msgs/String JSON list (cubes, source "yolo" / "place")
  calls /vlm/detect (SetString, data = zone), /world_model/remove (SetString, optional, "id:<n>")

Cube localisation (same method as the IQL lab, see manipulation_experiment/SUBMISSION_NOTES.md): only the
DIRECTION of the camera-frame detection is trusted; the ray is intersected with the cube's top-face plane
z = floor_z + level * cube_size. The camera pose comes from arm FK (URDF chain, == TF chain) at the
commanded joint angles, so it does not depend on the detection's TF frame.

Dry run: Manipulation(node, dry_run=True) logs servo commands instead of publishing them and simulates
the gripper read (used by test/manip_dry_run.py).
"""
import json
import math
import os
import re
import threading
import time

import numpy as np
import yaml
from geometry_msgs.msg import Pose
from interfaces.srv import SetString
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from rclpy.time import Time
from std_msgs.msg import String

from demo_mission import arm
from demo_mission.common import LATCHED, dumps

COLORS = ('red', 'green', 'blue')

# Default pose = vendor startup pose (driver/controller/config/init_pose.yaml servo section) = the zone pose
# skill_server.arm_to('default') sends (skill_server imports this list). Gripper untouched.
# (500/750/0/375 is the vendor "horizontal" preset, NOT the startup pose.)
DEFAULT_PULSES = [500, 765, 15, 220, 500]

# Look poses, pulses for servos 1-5 (camera footprints computed with arm.camera_footprint, floor, base frame):
LOOK_POSES = {
    # camera at (0.26, 0, 0.33) looking straight down: floor x 0.13..0.43, |y| <= 0.27 (all of the reach)
    'near': [500, 400, 300, 80, 500],
    # the FRONT strip of the desk (12-17: a cube 5 cm from the desk's front edge was in no look: 'near' covers the
    # desk top from 20 cm ahead of the robot centre, the desk starts at 18 and a cube must be seen whole).
    # Camera (0.15, 0, 0.35) looking down at (0.22, 0): desk top x 0.13..0.35, |y| <= 0.21. Fingertips 7 cm above
    # the desk -> NOT used over the hole box.
    'front': [500, 616, 113, 104, 500],
    # same, arm turned 40 deg left / right: adds |y| up to ~0.45
    'near_left': [667, 400, 300, 80, 500],
    'near_right': [333, 400, 300, 80, 500],
    # vendor "look_center" (used in the IQL lab): camera (0.28, 0, 0.33), x 0.20..0.55, |y| <= 0.34
    'far': [500, 360, 355, 90, 500],
    # vendor "init" action pose: camera (0.09, 0, 0.375) 30 deg below horizontal: x 0.34 -> horizon.
    # Sees standing pictures / walls; used for the VLM.
    'wide': [500, 765, 15, 220, 500],
    # 'wide' with the wrist tipped up (servo 4: 220 -> 315): camera ~7 deg below horizontal, so the WHOLE
    # picture sheet behind the desk is in view (in 'wide' its top half is cut off: Gemini was unsure about
    # the apple, the local detector called half a dog a cat). Model only, check on hardware.
    'high': [500, 765, 15, 315, 500],
}
SCAN_SEQUENCE = ['wide', 'high', 'front', 'far', 'near', 'near_left', 'near_right']
VLM_LOOKS = ['wide', 'near']            # where /vlm/detect is called during scan_zone
PICTURE_LOOKS = ['high']                # where only the zone PICTURE is looked for (whole sheet in view)
CUBE_LOOKS = ['front', 'far', 'near', 'near_left', 'near_right']
# 'quick' scan (user 2026-12-11: no need for three pictures of the table, nor for the wall picture once the
# exploration has named it): rest pose (box check only), then TWO looks at the table; Gemini once, at 'near'
# (button / hole; also what tells a red cube from the button). 'near' alone covers the whole desk (|y| <= 0.27 m);
# 'far' is the second viewpoint the stack-level check needs.
QUICK_SEQUENCE = ['wide', 'front', 'far', 'near']
# 'detail' = after a missed grab (user 2026-12-12): the three looks straight down again, still no wall picture
DETAIL_SEQUENCE = ['wide', 'front', 'far', 'near', 'near_left', 'near_right']

PARAMS = {
    'floor_z': 0.007,          # m, floor in base_footprint where the fingertips touch (lab, 2026-11-27)
    'cube_size': 0.03,         # m
    'grasp_height': 0.0225,    # m, calibrated fingertip point above the cube's bottom when grasping. MUST equal the
                               # z labels in config/arm_calib.yaml (user's grab poses, 2026-12-05: 5-10 mm below the
                               # cube top = bottom + 22.5 mm). Pick reproduces those poses; place uses it as the held
                               # cube's bottom offset (too small -> the placed cube hits its support).
    'approach': 0.06,          # m, pre-grasp / pre-place height above the grasp / place tcp
    'lift_z': 0.13,            # m, tcp height after grasping (base frame)
    'place_clearance': 0.004,  # m, held cube bottom above the support when released (0.008 dropped + rotated the cube on hardware)
    'hole_drop': 0.03,         # m, held cube bottom above the hole's z when released (simple mode)
    # The real hole (user 2026-12-10): a 30 x 20 x 8 cm box lying flat on the desk (desk rotated 90 deg), its
    # front face flush with the desk's front edge; square opening in the middle of the top, cube size + 3.5 mm
    # toward the robot, + 4.5 mm sideways, dark inside. 1.75 / 2.25 mm of slack per side: the arm alone
    # (4-8 mm) cannot hit that, so place_on hole works RELATIVE to what the camera sees (see _place_in_hole).
    'hole_precise': True,      # False = old behaviour: release hole_drop above the world-model hole
    'hole_box_height': 0.0635,  # m, box top above the desk (user measured: 63.5 mm, 22.85 cm above the floor; was 0.08)
    'hole_from_front': 0.10,   # m, hole centre behind the desk's front edge (box 20 cm deep, hole in the middle)
    'hole_desk_front_x': 0.185,  # m, desk front edge from the robot centre when docked (body front 0.16 + gap)
    'hole_size': [0.036, 0.038],  # m, opening along x (toward the robot) and y: cube 29 mm + 3.5 / 4.5 mm PER SIDE
                                  # (camera, with the cube top as ruler: 35-38 mm). Also the RULER for the droop check
    'hole_max_reach': 0.32,      # m, opening centre further than this from the robot centre: refuse, robot too far
    'droop_check': False,        # OFF for good (2026-12-17). It read the 38 mm opening as 44 mm, raised the joint-3 offset
    #                              by +5 deg (2.6 -> 7.6) and the very next move let the cube go 3-4 cm ABOVE the box top:
    #                              +5 deg lifts the fingertips by about that much, so the arm was NOT hanging 5 deg low.
    #                              The opening looks bigger in that look for another reason; whatever it is, it must not
    #                              be turned into an elbow angle. (History: off 12-12 run 7, on again run 8, +3..+5 deg at
    #                              every insertion since, while the scan looks fitted 2.6 deg.)
    'droop_max_step': 5.0,       # deg, largest change of the joint-3 offset one check may make
    'hole_stage_back': 0.030,    # m, ... and this much nearer to the robot than the opening
    'hole_stage_offset': 0.045,  # m, the cube is first put down this far beside the hole
    'hole_side_tol': 0.006,      # m, forward error cube vs opening that is corrected by RE-PLACING the cube before the
                                 # sideways move. Recording 12-11 02:17: a re-place lands +-5 mm from where it was
                                 # meant (a +2 mm correction gave -6.4), so smaller errors go into the final move instead
    'hole_side_gain': 0.96,      # x the measured sideways shift cube -> opening (0.96 = 2 mm less on 50 mm)
    'hole_bias': [-0.0015, 0.0],  # m (forward, sideways) added to the final target
    'hole_direct': False,        # True (or place_on "hole direct"): no staging, straight from the hand into the opening
    'hole_slow': 1.5,            # x: the moves of the hole routine take this many times longer than normal
    'hole_grip_below_top': 0.005,  # m, in the hole routine the fingertips grip this far below the cube's TOP face
    'hole_insert_depth': 0.018,   # m, cube bottom this far below the box top when released (user 12-11: back to
                                 # 14.5 after trying 5 and 0)
    'hole_unwedge_tries': 2,     # a cube that wedges on the opening gets the seat move (grip, lift straight up, drop)
    'hole_seat_tries': 4,        # grips per seat move (jaws across, turned 90 deg, ...)
    'hole_seat_lift': 0.012,     # m, how far the gripped cube is lifted straight up before it is let go
    'hole_push_tries': 2,        # pushes on the raised edge of a wedged cube before it is pulled out (0 = off)
    'hole_push_inset': 0.006,    # m, the fingertips come down this far INSIDE the opening's rim, on the raised side
    'hole_push_z': 0.002,        # m above the box top where the push ends (the fingertips stay over the opening)
    'hole_tamp': False,          # after the release, press the cube down with the closed gripper
    'hole_tamp_depth': 0.010,    # m, how far below "fingertips touch the box top" the press goes
    'hole_lift': 0.003,          # m, every grasp / put-down ON the box top is done this much higher: the
                                 # fingertips brushed the box (user 12-11: the gripper must not touch it)
    'hole_max_shift': 0.09,    # m, refuse a relative move longer than this (something was measured wrong)
    'release_pulse': 330,      # gripper pulse to release (not fully open: don't knock neighbours)
    'press_time': 0.35,        # s for the down stroke onto the button (1.5 until 12-18: too gentle to click it)
    'press_depth': 0.034,      # m (12-18 user: lower; the 0.032 of 12-17 never ran, skill_server's default 0.022 overrode it), tcp target below the button's top (real button is stiff, ~1 mm travel: the servos push
                               # harder the deeper the target; 4 mm did not click, 20 mm did on hardware 2026-12-05)
    'button_top_bias': 0.0,    # m added to the VLM button z if the depth-image top isn't available (VLM z is noisy +-9 mm)
    'button_default_h': 0.02,
    'button_height': 0.040,      # m, measured button TOP above the desk; > 0 overrides depth/VLM (the close-up is too
                               # close for depth at the 16.5 cm desk and the VLM z is +-9 mm)  # m above floor, if the world model has no button z
    'free_clearance': 0.06,    # m, placed cube centre to any other known item
    'free_clearance_button': 0.11,  # m: button is 8 cm wide and its VLM position is a few cm off (blue landed ON it)
    'settle': 0.6,             # s, wait after a move before using camera frames
    'look_window': 1.2,        # s, detections collected per look
    'min_hits': 2,             # detections needed for a cube cluster during scan
    'cluster_dist': 0.05,      # m
    'closeup_match': 0.10,     # m, close-up detection must be this close to the expected position
    'sure_hits': 10,           # this many detections make a cube real even at low confidence ...
    'min_cube_conf_many': 0.3, # ... down to this confidence
    'verify_stack': True,      # after place_on cube_<c>: close-up look, the cube must sit on the target
    'verify_xy': 0.029,        # m: placed cube measured this close to the target's axis = stacked (measure is ~2.5 cm rough)
    'pick_attempts': 2,        # grasp tries inside one pick: a miss -> look again, aim at the image position
    'require_closeup': True,   # pick/stack fail if the close-up look does not see the cube (hardware: a blind
                               # grab at a stale position missed; failing lets the mission re-scan instead)
    'vlm_timeout': 65.0,       # s (Gemini deadline 22 s + first load of the local picture model)
    'button_refine': True,     # second /vlm/detect from close by before pressing
    'button_reject_dist': 0.07,  # m: a red 'cube' this close to the VLM button (or to a red det inside its box) is the button
    'depth_levels': True,      # stack level from the registered depth image at the detection pixel
    'depth_level_tol': 0.012,  # m: depth top height must be this close to a level's top plane
    'detect_stacked': False,   # True: use the detection's 3D z to decide floor / on-a-cube (PnP z is noisy)
    'hint_dist': 0.06,         # m, detection <-> known stacked cube (world model z) match radius
    'on_top_xy': 0.025,        # m, a cube within this xy of another and >= half a cube higher sits on it
    'optical_frame': 'depth_cam_color_optical_frame',
    # arm calibration: radial correction of every commanded tcp position (pick/place/press). Real robot
    # 2026-12-04, table 16.5 cm, cube 28 cm out: fingertips closed 1.2 cm beyond the cube -> -0.012;
    # then still grabbing the far edge of the cube -> -0.020.
    # Tune with skill_server -p reach_dr:=...  (+ = reach further).
    'reach_dr': 0.0,
    'arm_calib_file': '~/ros2_ws/src/demo_mission/config/arm_calib.yaml',  # '' = none; replaces reach_dr when loaded
    'calib_residual_weight': 0.5,
    # Correction of the calibration's bias at each cube level, base frame [forward, left, up] m. Applied to every
    # fingertip target at that level: pick of a level-L cube AND place that puts the held cube at level L
    # (place on a level-(L-1) cube, or level 1 on the desk). Hardware 2026-12-05: level-1 grabs held the top back
    # corner -> [+1, 0, -1.5] cm; with it green-on-red (level 2) was good. Same offset at every level (user).
    # 2026-12-10: forward part removed (+1 cm -> 0). It compensated the back-corner grabs caused by the
    # wrist-roll bug; with the wrist fixed the user reports grabs "too forward". Tune from the launch line:
    # grasp_fwd:=<m> grasp_down:=<m> (skill_server params, applied to all three levels).
    'grasp_offset_l1': [-0.009, 0.0, -0.015],   # user 2026-12-10 (full mission): grabs and stacks 8-10 mm too far forward
    'grasp_offset_l2': [-0.009, 0.0, -0.015],
    'grasp_offset_l3': [-0.009, 0.0, -0.015],
    'calib_grip_pulse': 430,   # arm_calib: gripper open just wider than a cube (held cube reads ~510)
    # arm sags when stretched: fingertips end lower the further out (real robot 2026-12-05, 16.5 cm desk:
    # 0 mm at 0.20 m, ~5 mm at 0.27 m, ~10 mm at 0.34 m) -> command this much higher per m beyond r0
    'z_sag_per_m': 0.075,
    'z_sag_r0': 0.20,
    'depth_min_range': 0.25,   # m: depth closer than this is invalid (Dabai); at the 16.5 cm desk the near looks are ~0.17 m  # 0 = pure affine calibration, 1 = pass exactly through every point
    'tower_axis_fusion': True, # place on a tower: mean of the top's close-up, its stored xy and the cubes below
    'cv_yaw': True,            # cube yaw from the top-face colour blob in the close-up image (fallback: YOLO PnP)
    'max_cube_range': 0.50,
    'min_cube_conf': 0.5,      # scan_zone: best YOLO confidence of a cube cluster (real cubes ~0.9; a phantom green 0.36)    # m from the robot centre: scan_zone ignores cubes further away (desk ends ~0.47)
}


def calib_inliers(points, max_err=0.020, min_keep=6):
    """Calibration points that agree with each other. Repeatedly drops the point that the affine map
    fitted to all the OTHER points predicts worst, while that error is > max_err (a cube the camera
    measured wrongly: 2 detections, or it saw the cube below). Returns (kept indices, [(index, error m)])."""
    P = np.asarray(points, float)
    keep, dropped = list(range(len(P))), []

    def loo(idx, i):
        o = [j for j in idx if j != i]
        A = np.hstack([P[o, 3:6], np.ones((len(o), 1))])
        X = np.linalg.lstsq(A, P[o, 0:3], rcond=None)[0]
        return float(np.linalg.norm(np.append(P[i, 3:6], 1.0) @ X - P[i, 0:3]))

    while len(keep) > max(min_keep, 5):
        errs = [(loo(keep, i), i) for i in keep]
        e, i = max(errs)
        if e <= max_err:
            break
        keep.remove(i)
        dropped.append((i, e))
    return keep, dropped


def _now():
    return time.monotonic()


class Aborted(Exception):
    """/skill/stop was called. Not a RuntimeError, so 'skip this look' handlers don't swallow it."""


def _wait_future(fut, timeout):
    ev = threading.Event()
    fut.add_done_callback(lambda _: ev.set())
    return ev.wait(timeout)


def _yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Manipulation:
    def __init__(self, node, dry_run=False, params=None, table_height=0.0):
        self.node = node
        self.log = node.get_logger()
        self.dry_run = dry_run
        self.p = dict(PARAMS)
        self.p.update(params or {})
        # items stand on a table table_height m above the floor: every support plane moves up with it
        # (grasp/place heights, ray-plane intersections, stack levels). 0.0 = items on the floor.
        self.table_height = float(table_height)
        self.floor_off = float(self.p['floor_z'])       # fingertips touch this far above a surface (0.007)
        self.p['floor_z'] = self.floor_off + self.table_height
        self.on_box_zone = False                        # current zone's desk carries the hole box
        self.calib = None               # {'points': [[cmd_x, cmd_y, act_x, act_y], ...]} base frame
        self._calib_new = []            # points collected by /skill/arm_calib this session
        self._calib_lv = []             # their stack levels
        self._calib_hover = None
        self._load_calib()
        cb = ReentrantCallbackGroup()
        # set by /skill/stop; checked before every step. skill_server shares its own Event (node.skill_abort).
        ev = getattr(node, 'skill_abort', None)
        self.abort = ev if isinstance(ev, threading.Event) else threading.Event()
        self.io = arm.ArmIO(node, cb)
        self.io.abort = self.abort
        if dry_run:
            self._sim_q = arm.pulses_to_q(DEFAULT_PULSES)
            self._sim_grip = 500
            self.sim_grip_closed_reading = 514     # tests can set 548 to simulate a miss
            self.io.send_pulses = self._dry_send
            self.io.joints = lambda: self._sim_q.copy()
            self.io.gripper_read = lambda: self._sim_grip
        # TF: reuse skill_server's buffer if it has one
        tfb = getattr(node, 'tf', None)
        from tf2_ros import Buffer, TransformListener
        if isinstance(tfb, Buffer):
            self.tf = tfb
        else:
            self.tf = Buffer()
            self._tfl = TransformListener(self.tf, node)
        self.lock = threading.Lock()
        self.holding = None             # colour held, 'unknown', or None
        self.button_seen = {}           # zone -> map xy where YOLO saw the button as a red 'cube' (scan_zone)
        self.zone_layout = {}           # zone -> 'normal' | 'box' from the LIDAR (docking only; "no back wall" also
        #                                 happens when something merely blocks the view: NOT proof of a box)
        self.zone_surface = {}          # zone -> 'box' | 'desk': what the DEPTH CAMERA saw in front (scan_zone)
        self.world = None               # last /world_model/items dict
        self.last_scan = {}             # zone -> list of cube detections (map frame) from our last scan
        self._cubes = []                # (t_recv, [det dicts]) from /yolo_detector/cubes
        self._poses = []                # (t_recv, det dict) from /yolo_detector/cube_pose
        self.det_pub = node.create_publisher(String, '/world_model/detections', 10)
        node.create_subscription(String, '/world_model/items', self._world_cb, LATCHED, callback_group=cb)
        node.create_subscription(String, '/yolo_detector/cubes', self._cubes_cb, 10, callback_group=cb)
        node.create_subscription(Pose, '/yolo_detector/cube_pose', self._pose_cb, 10, callback_group=cb)
        # registered depth (same pixels as RGB): measures each cube's real top-face height, so the
        # stack level is known even after a world-model reset (a mission re-scan erased tower heights)
        self._depth_raw, self._depth_K, self._depth_cache = None, None, (None, None)
        node.create_subscription(Image, '/depth_cam/depth/image_raw', self._depth_cb,
                                 qos_profile_sensor_data, raw=True, callback_group=cb)
        node.create_subscription(CameraInfo, '/depth_cam/depth/camera_info', self._info_cb,
                                 qos_profile_sensor_data, callback_group=cb)
        # colour image for the cube yaw from the top face (YOLO keypoint PnP yaw is unreliable)
        self._rgb = None
        node.create_subscription(Image, '/depth_cam/rgb/image_raw', self._rgb_cb,
                                 qos_profile_sensor_data, callback_group=cb, raw=True)
        self.vlm = node.create_client(SetString, '/vlm/detect', callback_group=cb)
        self.wm_remove = node.create_client(SetString, '/world_model/remove', callback_group=cb)

    # ======================= callbacks =======================
    def _world_cb(self, m):
        try:
            self.world = json.loads(m.data)
        except ValueError:
            self.log.warn('bad /world_model/items JSON')

    # camera images arrive serialized (raw=True) and are decoded only when a skill needs one: decoding
    # every 30 Hz frame in Python cost ~20 % CPU on the loaded Jetson (2026-12-05)
    def _depth_cb(self, raw):
        self._depth_raw = (raw, _now())

    @property
    def _depth(self):
        """(uint16 HxW depth image in mm, receive time) of the latest frame, or None."""
        r = self._depth_raw
        if r is None:
            return None
        if self._depth_cache[0] is not r:
            from rclpy.serialization import deserialize_message
            m = deserialize_message(r[0], Image)
            img = (np.frombuffer(m.data, dtype=np.uint16).reshape(m.height, m.width)
                   if m.encoding in ('16UC1', 'mono16') else None)
            self._depth_cache = (r, None if img is None else (img, r[1]))
        return self._depth_cache[1]

    def _rgb_cb(self, raw):
        self._rgb = (raw, _now())        # decoded only when needed

    def _rgb_frame(self):
        if self._rgb is None or _now() - self._rgb[1] > 1.0:
            return None
        try:
            from cv_bridge import CvBridge
            if not hasattr(self, '_bridge'):
                self._bridge = CvBridge()
            from rclpy.serialization import deserialize_message
            return self._bridge.imgmsg_to_cv2(deserialize_message(self._rgb[0], Image), 'bgr8')
        except Exception as e:
            self.log.warn(f'rgb decode: {e}')
            return None

    def _cv_yaw(self, p_base, color, level, frame=None, q=None, top_z=None):
        """Cube yaw (base frame, rad, in [-45, 45) deg) from the colour blob of its top face in the current
        close-up image, or (None, why). The blob's rotated rectangle corners are projected onto the cube's
        top plane, so the camera tilt is accounted for."""
        import cv2
        frame = self._rgb_frame() if frame is None else frame
        q = self.io.joints() if q is None else q
        if frame is None or q is None or color not in COLORS:
            return None, 'no image'
        fz, cs = self.p['floor_z'], self.p['cube_size']
        top = fz + level * cs if top_z is None else float(top_z)
        C = arm.fk(q, 'cam')
        pr = arm.project(q, [p_base[0], p_base[1], top])
        if pr is None:
            return None, 'behind camera'
        u, v, d = pr
        side = arm.CAM_K[0, 0] * cs / d
        h, w = frame.shape[:2]
        r = int(1.6 * side)
        x0, x1, y0, y1 = max(0, int(u) - r), min(w, int(u) + r), max(0, int(v) - r), min(h, int(v) + r)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return None, 'off image'
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        H, S, V = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
        ok = (S >= 90) & (V >= 50)
        hue = {'red': (H <= 20) | (H >= 160), 'green': (H > 35) & (H < 95), 'blue': (H >= 95) & (H < 140)}[color]
        mask = (ok & hue).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [c for c in cnts if cv2.contourArea(c) > 0.3 * side * side]
        if not cnts:
            return None, 'no colour blob'
        cu, cv_ = u - x0, v - y0
        best = min(cnts, key=lambda c: abs(cv2.pointPolygonTest(c, (float(cu), float(cv_)), True)))
        box = cv2.boxPoints(cv2.minAreaRect(best)) + [x0, y0]
        Kinv = np.linalg.inv(arm.CAM_K)
        pts = []
        for bu, bv in box:
            hit = arm.ray_floor_hit(C, Kinv @ np.array([bu, bv, 1.0]), top)
            if hit is None:
                return None, 'ray miss'
            pts.append(np.asarray(hit)[:2])
        e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
        l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
        if not (0.5 * cs < min(l1, l2) and max(l1, l2) < 2.0 * cs):
            return None, f'blob {l1 * 1000:.0f}x{l2 * 1000:.0f} mm is not a cube top'
        # side faces seen at an angle stretch the blob along the view direction: use the shorter edge's
        # direction unless the blob is square-ish (then both edges agree mod 90)
        e = e1 if l1 <= l2 else e2
        yaw = math.atan2(e[1], e[0])
        yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        return yaw, f'{l1 * 1000:.0f}x{l2 * 1000:.0f} mm'

    def _top_colours(self, xy, top_z, yaw=0.0, frame=None, q=None, shrink=0.85):
        """What colour is where a cube's TOP FACE should be? Share of red / green / blue among the pixels of
        the (shrunk) top-face square at base xy, height top_z, or None if it is not in the image.
        Stack check: the placed colour there = it is on top; the colour of the cube below there = nothing on it."""
        import cv2
        frame = self._rgb_frame() if frame is None else frame
        q = self.io.joints() if q is None else q
        if frame is None or q is None:
            return None
        cs = self.p['cube_size'] * shrink / 2
        c, s_ = math.cos(yaw or 0.0), math.sin(yaw or 0.0)
        poly = []
        for dx, dy in ((-cs, -cs), (cs, -cs), (cs, cs), (-cs, cs)):
            pr = arm.project(q, [xy[0] + c * dx - s_ * dy, xy[1] + s_ * dx + c * dy, top_z])
            if pr is None:
                return None
            poly.append(pr[:2])
        poly = np.array(poly)
        h, w = frame.shape[:2]
        if poly[:, 0].min() < 2 or poly[:, 1].min() < 2 or poly[:, 0].max() > w - 3 or poly[:, 1].max() > h - 3:
            return None
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, poly.astype(np.int32), 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[mask > 0]
        if len(hsv) < 20:
            return None
        H, S, V = hsv[:, 0].astype(int), hsv[:, 1], hsv[:, 2]
        ok = (S >= 90) & (V >= 45)
        n = float(len(hsv))
        return {'red': float((ok & ((H <= 20) | (H >= 160))).sum()) / n, 'green': float((ok & (H > 35) & (H < 95)).sum()) / n,
                'blue': float((ok & (H >= 95) & (H < 140)).sum()) / n}

    def _cv_top_center(self, p_base, color, level, yaw=None, frame=None, q=None, top_z=None):
        """Cube centre xy (base frame) from the colour blob in the current close-up image, or (None, why).
        Independent of YOLO. The blob = top face + the side faces the camera sees; projected onto the top
        plane the side faces only stretch it TOWARD the camera, so the blob's far edge is the top face's far
        edge. Centre = far edge minus half the cube along the view direction, blob middle across it."""
        import cv2
        frame = self._rgb_frame() if frame is None else frame
        q = self.io.joints() if q is None else q
        if frame is None or q is None or color not in COLORS:
            return None, 'no image'
        fz, cs = self.p['floor_z'], self.p['cube_size']
        top = fz + level * cs if top_z is None else float(top_z)   # top_z: cube standing on something else (box)
        C = arm.fk(q, 'cam')
        pr = arm.project(q, [p_base[0], p_base[1], top])
        if pr is None:
            return None, 'behind camera'
        u, v, d = pr
        side = arm.CAM_K[0, 0] * cs / d
        h, w = frame.shape[:2]
        r = int(2.2 * side)
        x0, x1, y0, y1 = max(0, int(u) - r), min(w, int(u) + r), max(0, int(v) - r), min(h, int(v) + r)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return None, 'off image'
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        H, S, V = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
        hue = {'red': (H <= 20) | (H >= 160), 'green': (H > 35) & (H < 95), 'blue': (H >= 95) & (H < 140)}[color]
        mask = ((S >= 90) & (V >= 50) & hue).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = [c for c in cnts if cv2.contourArea(c) > 0.3 * side * side]
        if not cnts:
            return None, 'no colour blob'
        cu, cv_ = u - x0, v - y0
        best = min(cnts, key=lambda c: abs(cv2.pointPolygonTest(c, (float(cu), float(cv_)), True)))
        if best[:, 0, 0].min() <= 1 or best[:, 0, 1].min() <= 1 or best[:, 0, 0].max() >= x1 - x0 - 2 \
                or best[:, 0, 1].max() >= y1 - y0 - 2:
            return None, 'blob cut off'
        Kinv = np.linalg.inv(arm.CAM_K)
        pts = []
        for bu, bv in best[::max(1, len(best) // 80), 0, :]:
            hit = arm.ray_floor_hit(C, Kinv @ np.array([bu + x0, bv + y0, 1.0]), top)
            if hit is not None:
                pts.append(np.asarray(hit)[:2])
        if len(pts) < 8:
            return None, 'ray miss'
        pts = np.array(pts)
        cen = pts.mean(0)
        vdir = cen - C[:2, 3]
        n = np.linalg.norm(vdir)
        if n < 1e-3:                     # camera straight above: no side faces, the blob IS the top
            return cen, 'top view'
        vdir /= n
        wdir = np.array([-vdir[1], vdir[0]])
        a = (yaw if yaw is not None else 0.0) - math.atan2(vdir[1], vdir[0])
        half = cs / 2 * (abs(math.cos(a)) + abs(math.sin(a)))     # half extent of the square along any axis
        pv_, pw = pts @ vdir, pts @ wdir
        far = float(np.percentile(pv_, 98))
        wid = float(np.percentile(pw, 98) - np.percentile(pw, 2))
        if not (0.6 * cs < wid < 2.2 * cs):
            return None, f'blob {wid * 1000:.0f} mm wide is not a cube'
        mid = float(np.percentile(pw, 98) + np.percentile(pw, 2)) / 2
        return (far - half) * vdir + mid * wdir, f'blob {wid * 1000:.0f} mm wide'

    def _find_hole(self, p_prior, top, frame=None, q=None, max_dist=0.07):
        """The box's dark opening in the current image: (centre xy in base, yaw in [-45, 45) deg as rad,
        (size along its two edges, m)) or (None, why). The opening lies in the plane z = top (box top).
        p_prior: where it should be (base xy). Dark = much darker than the box top around it and not coloured
        (a cube's shaded side is dark too, but saturated)."""
        import cv2
        frame = self._rgb_frame() if frame is None else frame
        q = self.io.joints() if q is None else q
        if frame is None or q is None:
            return None, 'no image'
        C = arm.fk(q, 'cam')
        pr = arm.project(q, [p_prior[0], p_prior[1], top])
        if pr is None:
            return None, 'behind camera'
        u, v, d = pr
        h, w = frame.shape[:2]
        px_per_m = arm.CAM_K[0, 0] / d
        r = int(max_dist * px_per_m + 0.03 * px_per_m)
        x0, x1, y0, y1 = max(0, int(u) - r), min(w, int(u) + r), max(0, int(v) - r), min(h, int(v) + r)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None, 'off image'
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame[y0:y1, x0:x1], (3, 3), 0), cv2.COLOR_BGR2HSV)
        S, V = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
        plain = S < 90
        if plain.sum() < 50:
            return None, 'no box surface in view'
        ref = float(np.percentile(V[plain], 75))                 # brightness of the box top
        # near-black pixels have a meaningless (noisy, often high) saturation: the S test hid most of the opening
        mask = ((V < 0.5 * ref) & ((S < 110) | (V < 60))).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        Kinv = np.linalg.inv(arm.CAM_K)
        want = sorted(float(v) for v in self.p['hole_size'])
        best, why = None, 'no dark square of the right size'
        for c in cnts:
            if cv2.contourArea(c) < 0.25 * (want[0] * px_per_m) ** 2:
                continue
            xb, yb, wb, hb = cv2.boundingRect(c)
            if xb <= 0 or yb <= 0 or xb + wb >= x1 - x0 - 1 or yb + hb >= y1 - y0 - 1:
                continue                                         # touches the window border: not the whole opening
            box = cv2.boxPoints(cv2.minAreaRect(c)) + [x0, y0]
            pts = [arm.ray_floor_hit(C, Kinv @ np.array([bu, bv, 1.0]), top) for bu, bv in box]
            if any(p is None for p in pts):
                continue
            pts = np.array(pts)[:, :2]
            e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
            l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
            lo_, hi_ = sorted((l1, l2))
            if not (0.75 * want[0] < lo_ and hi_ < 1.35 * want[1]):
                why = f'dark blob {l1 * 1000:.0f} x {l2 * 1000:.0f} mm is not the opening'
                continue
            cen = pts.mean(0)
            dist = float(np.linalg.norm(cen - np.asarray(p_prior[:2], float)))
            if dist > max_dist:
                continue
            yaw = math.atan2(e1[1], e1[0])
            yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
            if best is None or dist < best[3]:
                best = (cen, yaw, (l1, l2), dist)
        if best is None:
            return None, why
        return best[:3], f'opening {best[2][0] * 1000:.0f} x {best[2][1] * 1000:.0f} mm, {best[3] * 100:.1f} cm from the expected spot'

    def _hole_prior(self, zone, Tbm):
        """Where the hole should be (base xy): world-model hole of this zone, else the box geometry."""
        item, pb = self._nearest(self._items('hole', zone), Tbm)
        if item is not None and pb is not None and 0.15 < pb[0] < 0.45 and abs(pb[1]) < 0.2:
            return np.array([pb[0], pb[1]]), 'world model'
        return np.array([self.p['hole_desk_front_x'] + self.p['hole_from_front'], 0.0]), 'box geometry'

    def wall_range(self, max_age=0.4):
        """Distance (m, robot frame x) to the WALL behind the desk, from the depth image of the pose the arm is
        in now: median over the points straight ahead that lie above the box top and below the wall's top edge.
        The wall is 0.5-0.8 m from the camera, where the depth camera is good (it is not below 0.25 m). Used to
        measure how far the base REALLY moved while closing in on the box (user idea, 2026-12-11).
        (x, n points) or (None, why)."""
        d = self._depth
        if d is None or _now() - d[1] > max_age:
            return None, 'no fresh depth image'
        img = d[0]
        h, w = img.shape[:2]
        vs, us = np.mgrid[0:h:4, int(0.2 * w):int(0.8 * w):6]
        z = img[vs, us].astype(float) / 1000.0
        ok = (z > 0.35) & (z < 1.6)
        if ok.sum() < 30:
            return None, 'no depth straight ahead'
        K = arm.CAM_K
        sx, sy = w / float(arm.CAM_W), h / float(arm.CAM_H)
        pc = np.stack([(us[ok] / sx - K[0, 2]) / K[0, 0] * z[ok], (vs[ok] / sy - K[1, 2]) / K[1, 1] * z[ok], z[ok],
                       np.ones(int(ok.sum()))])
        pb = arm.fk(self.io.joints(), 'cam') @ pc
        top = self.table_height + float(self.p['hole_box_height'])
        m = (pb[2] > top + 0.04) & (pb[2] < top + 0.15) & (np.abs(pb[1]) < 0.15)
        if m.sum() < 30:
            return None, f'wall not in view ({int(m.sum())} points)'
        x, y = pb[0][m], pb[1][m]
        keep = np.abs(x - np.median(x)) < 0.05
        x, y = x[keep], y[keep]
        self._wall_yaw = float(math.atan(np.polyfit(y, x, 1)[0])) if len(x) >= 30 and np.ptp(y) > 0.12 else None
        return float(np.median(x)), int(len(x))

    def _push_wedged(self, pc, hc, hyaw, top, tilt, yaw_cmd, color, look, ik, mv):
        """Push the RAISED edge of a wedged cube straight down. pc = where the cube's colour is seen, hc / hyaw =
        the opening. Returns (pc, still, message) of the look after the last push: pc None or still not None =
        the cube is in. The fingertips come down over the OPENING, hole_push_inset inside its rim on the raised
        side, to hole_push_z above the box top: they never reach the box."""
        cs = self.p['cube_size']
        half = 0.5 * float(min(self.p['hole_size']))
        inset = float(self.p['hole_push_inset'])
        z_push = top + self.floor_off + float(self.p['hole_push_z'])
        z_hover = top + self.floor_off + cs + 0.025
        c, s_ = math.cos(hyaw), math.sin(hyaw)
        msgs, still = [], None
        for n in range(int(self.p['hole_push_tries'])):
            d = np.asarray(pc[:2], float) - np.asarray(hc[:2], float)
            dl = np.array([c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]])       # in the opening's own axes
            if np.linalg.norm(dl) < 0.002:
                # sits centred: it leans along the tool (forward / back). Far edge first, then the near one.
                ul, side = np.array([1.0 if n % 2 == 0 else -1.0, 0.0]), ('far' if n % 2 == 0 else 'near')
            elif abs(dl[0]) >= abs(dl[1]):
                ul, side = np.array([math.copysign(1.0, dl[0]), 0.0]), ('far' if dl[0] > 0 else 'near')
            else:
                ul, side = np.array([0.0, math.copysign(1.0, dl[1])]), ('left' if dl[1] > 0 else 'right')
            u = np.array([c * ul[0] - s_ * ul[1], s_ * ul[0] + c * ul[1]])
            pt = np.asarray(hc[:2], float) + u * (half - inset)
            q_h, _ = ik(pt, z_hover, yaw_cmd, tilt)
            q_p, _ = ik(pt, z_push, yaw_cmd, tilt)
            if q_h is None or q_p is None:
                msgs.append(f'{side} edge out of reach')
                break
            self._gripper(arm.GRIPPER_CLOSE, 0.6)
            mv(q_h, 1.0)
            mv(q_p, 1.2, check_path=False)                 # straight down on the raised edge
            self._sleep(0.4)
            mv(q_h, 0.8, check_path=False)
            self._gripper(self.p['release_pulse'], 0.5)
            msgs.append(f'pushed the {side} edge (cube was {np.linalg.norm(d) * 1000:.0f} mm off centre)')
            if not look(hc):
                break
            pc2, _why = self._cv_top_center(np.array([hc[0], hc[1], top]), color, 1, yaw=hyaw, top_z=top + cs / 2)
            still, _ = self._find_hole(hc, top, max_dist=0.03)
            if pc2 is None or still is not None:
                return pc2, still, 'wedged cube: ' + '; '.join(msgs) + ' -> it went in'
            pc = pc2
        return pc, still, 'wedged cube: ' + ('; '.join(msgs) or 'no push possible') + ' -> still on the opening'

    def _unwedge(self, zone, Tmb, color, pull=False):
        """SEAT a cube that sits wedged on the opening (one edge down in it, the other up on the rim): grip it where
        it sticks out, lift it STRAIGHT UP a little so it comes free and hangs level, let go: it drops in.
        Jaws across the opening first; if they close on nothing (the cube shows them its sloping faces), turned
        90 deg (hardware 2026-12-11: that grip-and-lift freed the cube; the user: "that move is genius").
        Every move near the cube is vertical with ONE tool lean: the first version leaned further for the lift,
        which swept the fingers sideways and pushed the box.  (ok = the opening is dark again, message)
        pull=True (user 2026-12-12): do NOT drop it back. Grip it by its sides at the box surface, lift it clear
        and keep it in the hand (ok = holding it): the caller then runs the whole insertion again (cube put down
        beside the opening, lined up, moved in)."""
        log = self.log
        top = self.table_height + float(self.p['hole_box_height'])
        base_z = top + self.floor_off + float(self.p['hole_lift'])
        cs = self.p['cube_size']
        slow = float(self.p['hole_slow'])
        prior, _ = self._hole_prior(zone, np.linalg.inv(Tmb))

        def cal(x, y, z):
            return self._calib_apply(np.array([x, y, z])) if self.calib else np.array([x, y, z])

        def see(at):
            q = arm.closeup_pose(np.array([at[0], at[1], top]))
            if q is None:
                return None, 'no camera pose'
            self._move(q, 1.2)
            self._sleep(self.p['settle'])
            return self._cv_top_center(np.array([at[0], at[1], top]), color, 1, yaw=0.0, top_z=top + cs / 2)

        self._gripper(arm.GRIPPER_OPEN, 0.5)
        pc, why = see(prior)
        if pc is None:
            self.arm_default()
            return False, f'seat: no {color} cube seen at the opening ({why})'
        pc2, _ = see(pc)                               # second look, centred on the cube itself
        pc = np.asarray(pc2 if pc2 is not None else pc, float)
        log.info(f'[hole] seat: {color} cube at ({pc[0]:.3f}, {pc[1]:.3f})')
        z_g = base_z + 0.004                           # fingertips just above the box top: the cube is widest there
        lift = float(self.p['hole_seat_lift'])
        # ONE lean that reaches the grip AND the lift. 2026-12-18 12:03: the grip alone was solved first (30 deg at
        # 30 cm), the lift is out of reach with that lean, and the pull-out gave up ("out of reach") although 40 deg
        # does both.
        q0 = ql0 = tilt = None
        for tl in (0, 10, 20, 30, 40, 50, 60):
            a_ = arm.ik_down(cal(pc[0], pc[1], z_g), tilts=(tl,), yaw=0.0)[0]
            b_ = arm.ik_down(cal(pc[0], pc[1], z_g + lift), tilts=(tl,), yaw=0.0)[0] if a_ is not None else None
            if a_ is not None and b_ is not None:
                q0, ql0, tilt = a_, b_, tl
                break
        qh0 = None
        for up in (0.035, 0.03, 0.025, 0.02):          # the hover above it, SAME lean (no sideways sweep)
            qh0 = arm.ik_down(cal(pc[0], pc[1], z_g + up), tilts=(tilt,), yaw=0.0)[0] if q0 is not None else None
            if qh0 is not None:
                break
        if q0 is None or ql0 is None:
            self.arm_default()
            return False, f'seat: the cube at ({pc[0]:.2f}, {pc[1]:.2f}) is out of reach'
        qh0 = ql0 if qh0 is None else qh0
        tried, msgs = [], []
        for n, turn in enumerate((0.0, math.pi / 2, -math.pi / 2, 0.0, math.pi / 2)):
            if len(tried) >= int(self.p['hole_seat_tries']):
                break
            q_g, q_l, q_h = q0.copy(), ql0.copy(), qh0.copy()
            for q_ in (q_g, q_l, q_h):
                q_[4] = arm.wrap(q0[4] + turn)
            if not all(arm.in_limits(q_) for q_ in (q_g, q_l, q_h)):
                continue
            tried.append(turn)
            self._gripper(arm.GRIPPER_OPEN, 0.5)
            self._move(q_h, 1.2 * slow)
            self._move(q_g, 0.8 * slow, check_path=False)          # straight down
            self._gripper(arm.GRIPPER_CLOSE, 1.0)
            self._sleep(0.3)
            held, g = self._gripper_held()
            log.info(f'[hole] seat: jaws turned {math.degrees(turn):+.0f} deg: gripper {g} -> {"holding" if held else "nothing"}')
            if held and pull:
                self._move(q_h, 0.8 * slow, check_path=False)      # straight up, clear of the opening, cube in hand
                self.holding = color
                return True, f'{color} cube pulled out of the opening (jaws {math.degrees(turn):+.0f} deg)'
            if held:
                self._move(q_l, 0.8 * slow, check_path=False)      # straight up, a little
                self._sleep(0.2)
            self._gripper(arm.GRIPPER_OPEN, 0.6)                    # let go: it drops
            self._sleep(0.4)
            self._move(q_h, 0.8 * slow, check_path=False)          # straight up and away
            if not held:
                continue
            left, why2 = see(pc)
            still, hm = self._find_hole(pc, top, max_dist=0.05)
            msgs.append(f'jaws {math.degrees(turn):+.0f} deg')
            if still is not None:
                self.holding = None
                return True, f'{color} cube seated: gripped ({", ".join(msgs)}), lifted {lift * 1000:.0f} mm, dropped; the opening is dark again'
            if left is None:
                self.holding = None
                return True, f'{color} cube seated ({", ".join(msgs)}): no longer visible at the opening'
            pc = np.asarray(left, float)
        self.holding = None
        self.arm_default()
        return False, (f'seat: the {color} cube still sits on the opening after {len(tried)} tries'
                       if msgs else f'seat: could not get a grip on the {color} cube')

    def _place_in_hole(self, zone, Tmb):
        """Put the held cube into the box opening. Everything is measured RELATIVE in one camera view, so the
        arm's absolute error cancels:
          1. look at the box top: find the opening (dark square);
          2. put the cube down on the box top beside the opening, turned like the opening;
          3. grasp + release it once at that spot (the jaws centre and square it), then look again: the image
             now shows cube AND opening -> exact shift and turn still needed;
          4. grasp again at the same spot, lift a little, move by exactly that shift (same arm tilt), turn,
             lower into the opening, release;
          5. look: the cube must not stick out of the box top.
        NOT TESTED ON HARDWARE (written 2026-12-10 from the box drawing): watch the first runs."""
        Tbm = np.linalg.inv(Tmb)
        placed = self.holding
        color = placed if placed in COLORS else None
        if color is None:
            return False, 'place_on hole needs a known cube colour in the gripper (pick it with the pick skill)'
        cs = self.p['cube_size']
        top = self.table_height + float(self.p['hole_box_height'])      # box top (base z)
        base_z = top + self.floor_off + float(self.p['hole_lift'])      # "fingertips touch" height on the box top, + margin
        gh, off = self.p['grasp_height'], self._level_offset(1)
        prior, src = self._hole_prior(zone, Tbm)
        log = self.log

        def look(p_xy):
            q = arm.closeup_pose(np.array([p_xy[0], p_xy[1], top]))
            if q is None:
                return False
            self._move(q, 1.0)
            self._sleep(self.p['settle'])
            return True

        def ik(p_xy, z, yaw, tilt=None):
            p = self._calib_apply(np.array([p_xy[0], p_xy[1], z])) if self.calib else np.array([p_xy[0], p_xy[1], z])
            tilts = (tilt,) if tilt is not None else (0, 10, 20, 30, 40, 50)
            q, t = arm.ik_down(p, tilts=tilts, yaw=yaw)
            if q is None and tilt is not None:
                q, t = arm.ik_down(p, yaw=yaw)                         # other tilt rather than no solution
            return q, t

        # 1. find the opening
        if not look(prior):
            self.arm_default()
            return False, f'hole: no camera pose for the box top at ({prior[0]:.2f}, {prior[1]:.2f})'
        hole, hmsg = self._find_hole(prior, top)
        if hole is None:
            # the box does not sit exactly where its geometry says (12-12 03:25: opening ~5 cm to the side,
            # "hole not found ... looked near (0.28, 0.00)"): anywhere in this picture will do
            hole, hmsg = self._find_hole(prior, top, max_dist=0.15)
        if hole is None:
            self.arm_default()
            return False, f'hole not found on the box top ({hmsg}; looked near ({prior[0]:.2f}, {prior[1]:.2f}) from {src})'
        if np.linalg.norm(np.asarray(hole[0], float) - np.asarray(prior, float)) > 0.015 and look(hole[0]):
            # The opening was off to one side of this look. Its size is only read right from a look CENTRED on it
            # (12-12 03:5x: an off-centre look read 45 mm for 38 and the droop check added +3.5 deg; the next,
            # centred look read 33 mm and took the 3.5 deg off again: +-1.5 cm of arm position from one insertion
            # to the next). So: look again, centred, and measure there.
            h2, m2 = self._find_hole(hole[0], top, max_dist=0.05)
            if h2 is not None:
                hole, hmsg = h2, m2 + ' (centred look)'
        hc, hyaw, hsize = hole
        log.info(f'[hole] {hmsg}; centre ({hc[0]:.3f}, {hc[1]:.3f}), turned {math.degrees(hyaw):.0f} deg')
        # DROOP CHECK. The elbow (joint 3) hangs lower as the battery drains; the camera is then closer to the box
        # than the model says, the opening looks too big and everything is placed too far out (hardware
        # 2026-12-11 02:05, 9.9 V: opening "44 x 40 mm", centre 3 cm too far, staging spot "out of reach").
        # The opening's real size is known, so: find the joint-3 offset at which it measures right, and use
        # that offset from now on for the camera AND for every arm command.
        if self.p['droop_check'] and not self.dry_run:
            def lateral(h):
                # the opening's edge that lies ACROSS the view direction. The edge along the view also shows the
                # dark inner wall on the far side and reads 3-5 mm too long (02:05: "43 x 39" for 36 x 38).
                cen, yaw_, (l1_, l2_) = h
                rad = math.atan2(cen[1] - arm.J1_XYZ[1], cen[0] - arm.J1_XYZ[0])
                return l1_ if abs(math.sin(yaw_ - rad)) > 0.707 else l2_

            true = float(self.p['hole_size'][1])
            seen = lateral(hole)
            if abs(seen / true - 1.0) > 0.05:
                frame, q0 = self._rgb_frame(), self.io.joints()
                best = None
                for ddeg in np.arange(-self.p['droop_max_step'], self.p['droop_max_step'] + 0.01, 0.25):
                    qd = np.array(q0, float)
                    qd[2] += math.radians(ddeg)
                    hh, _ = self._find_hole(hc, top, frame=frame, q=qd, max_dist=0.15)
                    if hh is not None:
                        err = abs(lateral(hh) - true)
                        if best is None or err < best[0]:
                            best = (err, ddeg)
                if best is not None and abs(best[1]) >= 0.5:
                    arm.J3_OFFSET += math.radians(best[1])
                    log.warn(f'[hole] droop check: the opening looked {seen * 1000:.0f} mm across, it is {true * 1000:.0f} mm -> '
                             f'joint 3 offset changed by {best[1]:+.2f} deg to {math.degrees(arm.J3_OFFSET):+.1f} deg')
                    hole, hmsg = self._find_hole(hc, top, max_dist=0.15)
                    if hole is None:
                        self.arm_default()
                        return False, f'hole lost after the droop correction ({hmsg})'
                    hc, hyaw, hsize = hole
                    log.info(f'[hole] after the droop correction: {hmsg}; centre ({hc[0]:.3f}, {hc[1]:.3f})')
            else:
                log.info(f'[hole] droop check: opening {seen * 1000:.0f} mm across (real {true * 1000:.0f}): arm model is right')
        # too far to work on? say so in plain words (02:05: "staging spot out of reach (50)" told the user nothing)
        if hc[0] > self.p['hole_max_reach']:
            self.arm_default()
            return False, (f'hole: the opening is {hc[0] * 100:.0f} cm from the robot centre, the arm works on the box top only up '
                           f'to {self.p["hole_max_reach"] * 100:.0f} cm: the robot stands about {(hc[0] - 0.285) * 100:.0f} cm too far '
                           f'from the box (still holding the {color} cube)')
        def mv(q, t, **k):                 # every move with the cube near the opening, slowed down (user 12-11)
            self._move(q, t * float(self.p['hole_slow']), **k)

        if self.p['hole_direct']:
            # DIRECT (experiment, user 12-11): no staging. One more look with the opening in the image centre (the
            # view the arm calibration was measured in; the first look read it 2 cm further out), then straight in.
            if look(hc):
                h3, m3 = self._find_hole(hc, top, max_dist=0.06)
                if h3 is not None:
                    log.info(f'[hole] direct: centred look: {m3}; centre ({h3[0][0]:.3f}, {h3[0][1]:.3f}) (first look ({hc[0]:.3f}, {hc[1]:.3f}))')
                    hc, hyaw = h3[0], h3[1]
            tgt = np.asarray(hc, float) + np.asarray(self.p['hole_bias'], float)
            z_grasp = base_z + gh + off[2]
            z_in = base_z - float(self.p['hole_lift']) - self.p['hole_insert_depth'] + gh + off[2]
            q_over, tilt = ik(tgt, z_grasp + 0.025, hyaw)
            q_in, _ = ik(tgt, z_in, hyaw, tilt)
            q_out, _ = ik(tgt, z_grasp + 0.065, hyaw, tilt)
            if any(v is None for v in (q_over, q_in, q_out)):
                self.arm_default()
                return False, f'hole direct: the opening at ({tgt[0]:.2f}, {tgt[1]:.2f}) is out of reach (still holding the cube)'
            log.info(f'[hole] direct: aiming at ({tgt[0]:.3f}, {tgt[1]:.3f}), tool tilt {tilt} deg')
            mv(q_over, 1.2)
            self._sleep(0.3)
            mv(q_in, 1.5, check_path=False)
            self._gripper(self.p['release_pulse'], 0.8)
            self._sleep(0.4)
            self.holding = None
            mv(q_out, 1.0, check_path=False)
            verdict = 'not checked'
            if look(hc):
                pc, why = self._cv_top_center(np.array([hc[0], hc[1], top]), color, 1, yaw=hyaw, top_z=top + cs / 2)
                still, _ = self._find_hole(hc, top, max_dist=0.03)
                if pc is not None and still is None:
                    self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
                    return False, (f'hole direct NOT verified: the {color} cube sits on the opening ({why}, '
                                   f'{np.linalg.norm(pc - hc) * 1000:.0f} mm from its centre)')
                verdict = 'opening still dark and open: cube is inside' if still is not None else 'cube no longer visible'
            self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
            pm = self._apply(Tmb, [hc[0], hc[1], top])
            self._publish([{'label': f'cube_{placed}', 'zone': zone, 'x': round(float(pm[0]), 4), 'y': round(float(pm[1]), 4),
                            'z': round(float(pm[2]), 4), 'conf': 0.6, 'source': 'place', 'in_hole': True}])
            return True, f'placed {placed} in the hole DIRECTLY at base ({tgt[0]:.3f}, {tgt[1]:.3f}) [{verdict}]'

        # 2. staging spot BESIDE the opening (same distance from the robot). Hardware 2026-12-11: one 56 mm
        # diagonal move from there put green in, but red caught the rim, rolled 45 deg and wedged. Now (user's
        # idea): line up ONE axis first, the forward one, where cube and opening lie side by side in the image and
        # the error can be measured and corrected in small steps; only then make the one straight sideways move
        # (mostly the base joint turning). In front of the opening the cube would hide it from the camera.
        side = -1.0 if hc[1] > 0 else 1.0
        # ... and hole_stage_back NEARER to the robot than the opening (user 12-11: it was lining the cube up on the
        # far side; recordings: the first look reads the opening ~3 cm too far, so the cube landed 33-35 mm beyond it)
        st = np.array([hc[0] - float(self.p['hole_stage_back']), hc[1] + side * self.p['hole_stage_offset']])
        # Grip the cube near its TOP (user 12-11: gripped at the bottom the fingers are down at the rim when the
        # cube goes in). Fingertips hole_grip_below_top under the cube's top face while it stands on the box.
        z_grasp = top + self.floor_off + cs - float(self.p['hole_grip_below_top'])
        z_rel = z_grasp + self.p['place_clearance']
        q_rel, tilt = ik(st, z_rel, hyaw)

        def poses(p_xy):
            return ik(p_xy, z_rel, hyaw, tilt)[0], ik(p_xy, z_grasp, hyaw, tilt)[0], ik(p_xy, z_rel + 0.05, hyaw, tilt)[0]

        q_rel, q_gr, q_up = poses(st)
        if q_rel is None or q_gr is None or q_up is None:
            self.arm_default()
            return False, f'hole: staging spot ({st[0]:.2f}, {st[1]:.2f}) on the box top is out of reach ({tilt})'
        mv(q_up, 1.2)
        mv(q_rel, 1.2, check_path=False)
        self._gripper(self.p['release_pulse'], 0.8)
        self._sleep(0.3)
        yaw_cmd, shift, h2c, h2yaw = hyaw, None, hc, hyaw
        for step in range(3):
            # 3. centring grasp (jaws square and centre the cube), release, look
            mv(q_gr, 0.6, check_path=False)
            self._gripper(arm.GRIPPER_CLOSE, 0.9)
            self._sleep(0.2)
            self._gripper(self.p['release_pulse'], 0.8)
            self._sleep(0.3)
            mv(q_up, 1.0, check_path=False)
            self.holding = None
            if not look(hc):
                self.arm_default()
                return False, 'hole: no camera pose for the second look (cube left on the box top)'
            hole2, h2msg = self._find_hole(hc, top)
            cc, cmsg = self._cv_top_center(np.array([st[0], st[1], top + cs / 2]), color, 1, yaw=hyaw, top_z=top + cs)
            if hole2 is None or cc is None:
                self.arm_default()
                return False, (f'hole: look {step + 1} failed (opening: {h2msg}; cube: {cmsg}); the {color} cube is on '
                               f'the box top beside the hole')
            h2c, h2yaw, _ = hole2
            # the jaws squared the cube to the gripper's REAL angle; if the image says that differs clearly from the
            # opening's angle, turn by the difference (small differences are below what the image can tell)
            yaw_cmd = hyaw
            cyaw, _ = self._cv_yaw(np.array([cc[0], cc[1], top + cs / 2]), color, 1, top_z=top + cs)
            if cyaw is not None:
                dyaw = (h2yaw - cyaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
                log.info(f'[hole] cube is turned {math.degrees(dyaw):+.1f} deg against the opening')
                if math.radians(4.0) < abs(dyaw) < math.radians(25.0):
                    yaw_cmd = hyaw + dyaw
            shift = h2c - cc
            dist = float(np.linalg.norm(shift))
            log.info(f'[hole] look {step + 1}: cube at ({cc[0]:.3f}, {cc[1]:.3f}), opening at ({h2c[0]:.3f}, {h2c[1]:.3f}): '
                     f'forward {shift[0] * 1000:+.1f} mm (to be lined up first), sideways {shift[1] * 1000:+.1f} mm')
            if not (0.02 < dist < self.p['hole_max_shift']):
                self.arm_default()
                return False, f'hole: measured shift {dist * 100:.1f} cm makes no sense; cube left on the box top'
            if abs(shift[0]) <= self.p['hole_side_tol'] or step == 2:
                break
            # forward correction only: pick it up, move it by the measured forward error, put it down, look again
            st2 = st + np.array([shift[0], 0.0])
            q_rel2, q_gr2, q_up2 = poses(st2)
            if q_rel2 is None or q_gr2 is None or q_up2 is None:
                break
            self._gripper(self.p['release_pulse'], 0.4)
            mv(q_gr, 0.8, check_path=False)
            self._gripper(arm.GRIPPER_CLOSE, 1.0)
            self._sleep(0.3)
            if self._gripper_held()[0] is False:
                self._gripper(arm.GRIPPER_OPEN)
                mv(q_up, 1.0, check_path=False)
                self.arm_default()
                return False, 'hole: could not re-grasp the cube beside the hole'
            mv(q_up, 0.8, check_path=False)
            mv(q_up2, 0.8, check_path=False)
            mv(q_rel2, 0.8, check_path=False)
            self._gripper(self.p['release_pulse'], 0.8)
            self._sleep(0.3)
            st, q_rel, q_gr, q_up = st2, q_rel2, q_gr2, q_up2
        # 4. grasp again, lift, move by exactly the measured shift (now almost purely sideways), lower, release.
        # THE CUBE MUST GO IN LEVEL (user 2026-12-17). The jaws hold it rigidly, so it stays exactly as level as it
        # stood on the box top ONLY IF the tool leans the same at the grasp and over the opening. Until now a pose
        # that was out of reach with the grasp's lean was quietly solved with another lean: the cube then went in
        # tilted by the difference (a cube leaning 30 deg is 41 mm long, the opening 36). Now ONE lean is chosen
        # that reaches every pose of this step, the smallest that does (gripper as upright as possible), and the
        # cube is gripped with THAT lean; no lean reaches both = no insertion.
        # commanded target = staging command + measured shift, + bias (user 12-11: the far edge of the opening
        # clipped the cube: aim nearer to the robot)
        # the sideways move (~50 mm from the staging spot) lands ~2 mm past the opening's centre (user, 12-12):
        # the camera measures the 38 mm opening as 40-41 mm, i.e. distances ~4 % long -> hole_side_gain
        tgt = st + shift * np.array([1.0, float(self.p['hole_side_gain'])]) + np.asarray(self.p['hole_bias'], float)
        z_hover = z_grasp + 0.025
        z_in = z_grasp - float(self.p['hole_insert_depth'])       # the cube's bottom this far below the box top

        def strict(p_xy, z, yaw, t):
            pp = self._calib_apply(np.array([p_xy[0], p_xy[1], z])) if self.calib else np.array([p_xy[0], p_xy[1], z])
            return arm.ik_down(pp, tilts=(t,), yaw=yaw)[0]

        chosen = None
        for t in (0, 10, 20, 30, 40, 50):
            qs = [strict(st, z_rel + 0.05, hyaw, t), strict(st, z_grasp, hyaw, t), strict(st, z_hover, hyaw, t),
                  strict(tgt, z_hover, yaw_cmd, t), strict(tgt, z_in, yaw_cmd, t), strict(tgt, z_hover + 0.04, yaw_cmd, t)]
            if all(q_ is not None for q_ in qs):
                chosen = (t, qs)
                break
        if chosen is None:
            self.arm_default()
            return False, ('hole: no single tool lean reaches both the cube beside the opening and the opening itself, so '
                           'the cube could not go in level; it is on the box top beside the hole (robot too far from the box?)')
        tilt, (q_up, q_gr, q_lift, q_over, q_in, q_out) = chosen
        log.info(f'[hole] cube gripped and put in with ONE tool lean ({tilt} deg): it stays level')
        self._gripper(self.p['release_pulse'], 0.4)
        mv(q_up, 1.2)
        mv(q_gr, 1.0, check_path=False)
        self._gripper(arm.GRIPPER_CLOSE, 1.0)
        self._sleep(0.3)
        held, g = self._gripper_held()
        if held is False:
            self._gripper(arm.GRIPPER_OPEN)
            mv(q_up, 1.0, check_path=False)
            self.arm_default()
            return False, f'hole: could not re-grasp the cube beside the hole (gripper {g})'
        self.holding = placed
        mv(q_lift, 0.8, check_path=False)
        mv(q_over, 1.2, check_path=False)
        self._sleep(0.3)
        mv(q_in, 1.5, check_path=False)
        self._gripper(self.p['release_pulse'], 0.8)
        self._sleep(0.4)
        self.holding = None
        mv(q_out, 1.0, check_path=False)
        # 4b. TAMP. At this reach the tool leans 30-40 deg, so the cube goes in leaning: 02:09 it was centred to 1 mm
        # and still wedged, one edge down in the opening and the other up on the rim (a cube leaning 30 deg is 41 mm
        # long, the opening 36). Press straight down on it with the closed gripper: the high edge goes down, the
        # cube turns level and drops. If it already fell in, the fingers meet nothing (it lies 3 cm lower).
        if self.p['hole_tamp']:
            q_t, _ = ik(tgt, base_z - float(self.p['hole_lift']) - float(self.p['hole_tamp_depth']), yaw_cmd, tilt)
            if q_t is not None:
                self._gripper(arm.GRIPPER_CLOSE, 0.6)
                mv(q_t, 1.0, check_path=False)
                self._sleep(0.3)
                mv(q_out, 0.8, check_path=False)
                self._gripper(self.p['release_pulse'], 0.5)
        # 5. did it go in? FAIL only on positive evidence that it did not (2026-12-08 lesson: "saw nothing" is not
        # evidence): a cube stuck on the rim covers the dark opening with its colour. If the opening is still
        # there as a dark square, the cube is inside, even if some of its colour shows down in the hole.
        verdict = 'not checked'
        if look(h2c):
            pc, why = self._cv_top_center(np.array([h2c[0], h2c[1], top]), color, 1, yaw=h2yaw, top_z=top + cs / 2)
            still, _ = self._find_hole(h2c, top, max_dist=0.03)
            if pc is not None and still is None and int(self.p['hole_push_tries']) > 0:
                # WEDGED: one edge of the cube is down in the opening, the opposite edge sits up on the rim. Push
                # that RAISED edge straight down with the closed fingertips (user 2026-12-17: another team gets
                # every cube in this way). Which edge is up? The cube is shifted toward it: the side where it
                # overhangs the rim. Along the opening's own two directions: forward / back or left / right.
                pc, still, pmsg = self._push_wedged(pc, h2c, h2yaw, top, tilt, yaw_cmd, color, look, ik, mv)
                log.info(f'[hole] {pmsg}')
                if pc is None or still is not None:
                    verdict = 'it wedged, the raised edge was pushed down: ' + (
                        'opening dark and open again: cube is inside' if still is not None
                        else 'cube no longer visible at the box top: in the hole')
            if pc is not None and still is None:
                # wedged on the rim: pull it out and do the whole insertion again (user 12-11)
                if getattr(self, '_unwedge_left', 0) > 0 and color:
                    self._unwedge_left -= 1
                    log.warn(f'[hole] the {color} cube is wedged on the opening ({why}): pulling it out, trying again')
                    ok_u, m_u = self._unwedge(zone, Tmb, color, pull=True)
                    log.info(f'[hole] {m_u}')
                    if ok_u:
                        # in the hand again: the WHOLE insertion once more (put down beside the opening, line up, move in)
                        ok2, m2 = self._place_in_hole(zone, Tmb)
                        return ok2, f'{m2} (it wedged first: {m_u})'
                    return False, f'hole NOT verified: {m_u}'
                self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
                return False, (f'hole NOT verified: the {color} cube sits on the opening ({why}, '
                               f'{np.linalg.norm(pc - h2c) * 1000:.0f} mm from its centre) and the opening is covered')
            if not verdict.startswith('it wedged'):
                verdict = ('opening still dark and open: cube is inside' if still is not None
                           else 'cube no longer visible at the box top: in the hole')
        self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
        pm = self._apply(Tmb, [h2c[0], h2c[1], top])
        self._publish([{'label': f'cube_{placed}', 'zone': zone, 'x': round(float(pm[0]), 4), 'y': round(float(pm[1]), 4),
                        'z': round(float(pm[2]), 4), 'conf': 0.6, 'source': 'place', 'in_hole': True}])
        return True, (f'placed {placed} in the hole at map ({pm[0]:.2f}, {pm[1]:.2f}) [{hmsg}; shift '
                      f'({shift[0] * 1000:+.0f}, {shift[1] * 1000:+.0f}) mm; {verdict}]')

    def _info_cb(self, m):
        if self._depth_K is None:
            self._depth_K = np.array(m.k, float).reshape(3, 3)

    def _depth_top_z(self, C, d):
        """Top-face centre height (base frame) from the depth image at the detection's pixel, or None."""
        if self._depth is None or self._depth_K is None or d.get('u') is None or d.get('v') is None:
            return None
        img, t = self._depth
        if _now() - t > 2.0:
            return None
        K = self._depth_K
        u, v = int(round(float(d['u']))), int(round(float(d['v'])))
        h, w = img.shape
        win = img[max(0, v - 2):min(h, v + 3), max(0, u - 2):min(w, u + 3)].astype(float)
        win = win[win > 0]
        if len(win) < 5:
            return None
        z = float(np.median(win)) * 1e-3
        if z < self.p['depth_min_range']:
            return None                   # too close for the depth camera: garbage (gave 'level 3' on hardware)
        p = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
        return float(self._apply(C, p)[2])

    def _depth_box_top(self, det):
        """Top height (base frame) of the object in a VLM box_2d (0-1000, [ymin,xmin,ymax,xmax]) from the
        registered depth image: 97th percentile of point heights in the central 60 % of the box."""
        box = det.get('box_2d') if isinstance(det, dict) else None
        log = self.node.get_logger()
        if box is None or self._depth is None or self._depth_K is None:
            log.warn(f'depth top: no box/depth/K (box {box is not None}, depth {self._depth is not None}, K {self._depth_K is not None})')
            return None
        img, t = self._depth
        if _now() - t > 2.0:
            log.warn(f'depth top: depth image {(_now() - t):.1f} s old')
            return None
        q = self.io.joints()
        if q is None:
            log.warn('depth top: no joint state')
            return None
        C = arm.fk(q, 'cam')
        h, w = img.shape
        y0, x0, y1, x1 = [float(b) / 1000.0 for b in box]
        cy0, cy1 = y0 + 0.2 * (y1 - y0), y1 - 0.2 * (y1 - y0)
        cx0, cx1 = x0 + 0.2 * (x1 - x0), x1 - 0.2 * (x1 - x0)
        r0, r1 = int(cy0 * h), max(int(cy1 * h), int(cy0 * h) + 1)
        c0, c1 = int(cx0 * w), max(int(cx1 * w), int(cx0 * w) + 1)
        patch = img[r0:r1, c0:c1].astype(float) * 1e-3
        vv, uu = np.mgrid[r0:r1, c0:c1]
        ok = patch >= self.p['depth_min_range']
        if ok.sum() < 10:
            log.warn(f'depth top: only {int(ok.sum())} valid depth pixels in the box')
            return None
        K = self._depth_K
        z = patch[ok]
        pts = np.stack([(uu[ok] - K[0, 2]) / K[0, 0] * z, (vv[ok] - K[1, 2]) / K[1, 1] * z, z, np.ones_like(z)], 1)
        zb = (pts @ C.T)[:, 2]
        top = float(np.percentile(zb, 97))
        log.info(f'depth top: {top * 1000:.1f} mm (box px r{r0}-{r1} c{c0}-{c1}, {len(zb)} pts, median {np.median(zb) * 1000:.1f} mm)')
        return top

    # targets (base x, y on the box top) of the raised looks used over the hole box
    BOX_LOOK_TARGETS = {'far': (0.32, 0.0), 'near': (0.26, 0.0), 'near_left': (0.28, 0.10), 'near_right': (0.28, -0.10)}

    def _look_q(self, name):
        """Joint angles of look pose ``name``. Over the hole box the low looks (camera 33 cm, fingertips 22 cm above
        the floor) would put the gripper INTO the 24.5 cm high box (hardware 2026-12-10: the gripper edge touched
        the box), so there they are replaced by looks from 19 cm above the box top (fingertips 8 cm clear)."""
        if getattr(self, 'on_box_zone', False) and name in self.BOX_LOOK_TARGETS:
            cache = self.__dict__.setdefault('_box_looks', {})
            if name not in cache:
                top = self.table_height + float(self.p['hole_box_height'])
                x, y = self.BOX_LOOK_TARGETS[name]
                cache[name] = arm.closeup_pose(np.array([x, y, top]))
            if cache[name] is not None:
                return cache[name]
            raise RuntimeError(f'no raised look pose "{name}" over the box')
        return arm.pulses_to_q(LOOK_POSES[name])

    def _box_in_view(self, frame=None):
        """True when the image from the rest ('wide') pose shows the hole box: a near-black, compact, four-sided
        blob (the opening, dark inside) lying in a bright plain surface (the box top), in the part of the image
        where the desk is. No heights are used (the camera model is several cm off in this pose)."""
        import cv2
        frame = self._rgb_frame() if frame is None else frame
        if frame is None:
            return False, 'no image'
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
        S, V = hsv[..., 1], hsv[..., 2]
        mask = (V < 60).astype(np.uint8) * 255
        mask[:int(0.25 * h)] = 0                                  # above the desk: wall, picture
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:4]:
            area = cv2.contourArea(c)
            x, y, bw, bh = cv2.boundingRect(c)
            if not (500 <= area <= 9000) or x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
                continue
            if area / max(cv2.contourArea(cv2.convexHull(c)), 1.0) < 0.88 or not (1.0 <= bw / max(bh, 1) <= 3.5):
                continue
            inside = np.zeros((h, w), np.uint8)
            cv2.drawContours(inside, [c], -1, 255, -1)
            if np.median(V[inside > 0]) > 25:                      # the opening is BLACK (V ~ 1); a dark green cube face
                continue                                          # in the shade reads 40-60 (two archived frames)
            ring = np.zeros((h, w), np.uint8)
            m = max(8, bh // 2)
            cv2.rectangle(ring, (x - m, y - m), (x + bw + m, y + bh + m), 255, -1)
            cv2.rectangle(ring, (x - 3, y - 3), (x + bw + 3, y + bh + 3), 0, -1)
            rv, rs = V[ring > 0], S[ring > 0]
            if len(rv) and np.median(rv) > 110 and np.median(rs) < 70 and np.mean(rv > 90) > 0.8:
                self._box_px = (x + bw / 2.0, y + bh / 2.0)
                return True, f'dark opening at pixel ({x + bw // 2}, {y + bh // 2}), {bw} x {bh} px, in a bright surface'
        return False, 'no dark opening in a bright surface'

    def _set_support(self, zone):
        """Height of the surface the cubes stand on in this zone. A desk in the box layout carries the 8 cm
        hole box over everything the arm can reach, so cubes there stand on the BOX TOP. Until 2026-12-10 they
        were treated as desk height: a place_on a cube there drove 7 cm too low, into the cube and the box."""
        # zone unknown (robot not within 12 cm of a recorded zone pose: after teleop, or AMCL has wandered) -> the
        # surface seen where the robot stands NOW ('_here'). 2026-12-11: without a zone the box check was skipped
        # and the scan went back to the low looks over the box.
        zone = zone or '_here'
        box = self.zone_surface.get(zone) == 'box' and self.table_height > 0.02 and not self.dry_run
        self.on_box_zone = box
        self.p['floor_z'] = self.floor_off + self.table_height + (float(self.p['hole_box_height']) if box else 0.0)

    def detector_down(self):
        """None if the cube detector is publishing, else a message that says how to start it.
        (2026-12-10: a whole arm calibration ran with YOLO not started: 15 x "no cube seen".)"""
        if self.dry_run:
            return None
        t = _now()
        if (self._cubes and t - self._cubes[-1][0] < 3.0) or self.node.count_publishers('/yolo_detector/cubes') > 0:
            return None
        return ('the cube detector is NOT running (nothing publishes /yolo_detector/cubes): start it with '
                '`ros2 launch yolo_detector pose_estimation.launch.py`')

    def _cubes_cb(self, m):
        try:
            dets = json.loads(m.data)
        except ValueError:
            return
        if isinstance(dets, dict):
            dets = dets.get('cubes') or dets.get('detections') or []
        t = _now()
        self._cubes.append((t, [d for d in dets if isinstance(d, dict)]))
        self._cubes = [c for c in self._cubes if t - c[0] < 5.0]

    def _pose_cb(self, m):
        t = _now()
        d = {'color': None, 'x': m.position.x, 'y': m.position.y, 'z': m.position.z, 'conf': 0.5,
             'quat': [m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w]}
        self._poses.append((t, d))
        self._poses = [c for c in self._poses if t - c[0] < 5.0]

    def _dry_send(self, pairs, duration):
        self.log.info(f'[dry-run] /servo_controller {duration:.1f}s {pairs}')
        for i, v in pairs:
            if 1 <= i <= 5:
                self._sim_q[i - 1] = arm.pulses_to_q([v])[0]
            elif i == arm.GRIPPER_ID:
                self._sim_grip = self.sim_grip_closed_reading if v >= arm.GRIPPER_CLOSE else v

    def check_abort(self):
        if self.abort.is_set():
            raise Aborted('stopped (/skill/stop)')

    def _sleep(self, t):
        if self.abort.wait(max(0.0, t)):
            raise Aborted('stopped (/skill/stop)')

    # ======================= frames =======================
    def T_map_base(self):
        """4x4 map <- base_footprint, or None. While anchored (from scan_zone until the next goto) this is
        the frozen map <- odom of the scan times the live odom <- base: AMCL jumps while the robot stands at
        a desk can't move the arm's targets (real robot 2026-12-05: AMCL still converging after a restart
        sent the pick to the wrong corner of the desk)."""
        if getattr(self, '_map_odom', None) is not None:
            To = self._T('odom', 'base_footprint')
            if To is not None:
                return self._map_odom @ To
        return self._T('map', 'base_footprint')

    def set_anchor(self):
        Tm, To = self._T('map', 'base_footprint'), self._T('odom', 'base_footprint')
        self._map_odom = Tm @ np.linalg.inv(To) if (Tm is not None and To is not None) else None

    def clear_anchor(self):
        self._map_odom = None

    def _T(self, target, source):
        try:
            t = self.tf.lookup_transform(target, source, Time())
        except Exception:
            return None
        tr, q = t.transform.translation, t.transform.rotation
        yaw = _yaw_of(q)
        T = np.eye(4)
        T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
        T[:3, 3] = [tr.x, tr.y, tr.z]
        return T

    @staticmethod
    def _apply(T, p):
        return (T @ np.append(np.asarray(p, float), 1.0))[:3]

    def _to_optical(self, vec, frame):
        """Rotate a camera-frame vector into the optical frame if the detection says another frame."""
        opt = self.p['optical_frame']
        if not frame or frame == opt or 'optical' in frame:
            return np.asarray(vec, float)
        try:
            t = self.tf.lookup_transform(opt, frame, Time())
        except Exception:
            return np.asarray(vec, float)
        q = t.transform.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        tr = t.transform.translation
        return R @ np.asarray(vec, float) + [tr.x, tr.y, tr.z]

    # ======================= perception =======================
    def collect_cubes(self, window=None, settle=None, hints=()):
        """Detections taken from the current (static) arm pose, in base frame:
        list of {'color', 'p' (cube centre, base), 'conf', 'yaw' (base, or None), 'level'}.

        Only the ray direction is trusted, so the cube's stack level picks the plane it is intersected
        with. Default level 1 (on the floor). hints = [(color, xy_base, level)] for cubes known to be
        stacked (world model z, e.g. towers we built): a detection of that colour (or without colour)
        whose ray hits the hint's level plane within hint_dist of the hint xy gets that level."""
        window = self.p['look_window'] if window is None else window
        settle = self.p['settle'] if settle is None else settle
        t0 = _now() + settle
        self._sleep(settle + window)
        q = self.io.joints()
        if q is None:
            return []
        C = arm.fk(q, 'cam')
        raw = [d for t, ds in self._cubes if t >= t0 for d in ds]
        if not any(t >= t0 for t, _ in self._cubes):     # no new-topic messages -> fallback topic
            raw = [d for t, d in self._poses if t >= t0]
        fz, cs = self.p['floor_z'], self.p['cube_size']
        out = []
        for d in raw:
            try:
                v = self._to_optical([float(d['x']), float(d['y']), float(d['z'])], d.get('frame'))
            except (KeyError, TypeError, ValueError):
                continue
            if not np.all(np.isfinite(v)) or v[2] <= 0:
                continue
            # level of the cube's top face: 1 on the floor, 2 on another cube (from the 3D point, coarse)
            direct = self._apply(C, v)
            level = int(np.clip(round((direct[2] - fz) / cs), 1, 3)) if self.p['detect_stacked'] else 1
            # depth camera: real top-face height -> stack level (trusted if it lands on a level plane)
            zt = self._depth_top_z(C, d) if self.p['depth_levels'] else None
            if zt is not None:
                lv = int(np.clip(round((zt - fz) / cs), 1, 3))
                if abs(zt - (fz + lv * cs)) < self.p['depth_level_tol']:
                    level = lv
            hit = arm.ray_floor_hit(C, v, fz + level * cs)
            col = d.get('color')
            col = col.lower().replace('_cube', '').replace('cube_', '') if isinstance(col, str) else None
            best = None
            for hcol, hxy, hlev in hints:
                if col not in (hcol, None):
                    continue
                h = arm.ray_floor_hit(C, v, fz + hlev * cs)
                if h is None:
                    continue
                dist = float(np.linalg.norm(h[:2] - np.asarray(hxy[:2], float)))
                if dist < self.p['hint_dist'] and (best is None or dist < best[0]):
                    best = (dist, hlev, h)
            if best is not None:
                level, hit = best[1], best[2]
            if hit is None:
                continue
            centre = hit - np.array([0, 0, cs / 2])
            yaw = None
            if d.get('quat') is not None:
                qx, qy, qz, qw = d['quat']
                Rm = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                               [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                               [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
                xb = C[:3, :3] @ Rm[:, 0]
                if abs(xb[2]) < 0.5:
                    yaw = math.atan2(xb[1], xb[0])
            alt = {}
            for lv in (1, 2, 3):                 # the same ray on each level's top plane (see _scan_zone)
                h_ = arm.ray_floor_hit(C, v, fz + lv * cs)
                if h_ is not None:
                    alt[lv] = np.array([h_[0], h_[1]])
            out.append({'color': col, 'p': centre, 'conf': float(d.get('conf', 0.5) or 0.5),
                        'yaw': yaw, 'level': level, 'alt': alt, 'hinted': best is not None})
        return out

    def _infer_levels(self, dets, notes):
        """STACK LEVEL FROM THE VIEWS THEMSELVES. A cube's position = its ray cut with the plane of its level. With
        the wrong level the hit point slides along the ray, differently from every look pose: the detections
        scatter. At the right level they agree. (2026-12-10: green stood ON red after a re-stack, was read at
        desk level 10 cm away, and the "re-pick" toppled the stack.) A higher level is accepted only if the
        detections agree clearly better there AND another cube lies under that spot."""
        fz_, cs_ = self.p['floor_z'], self.p['cube_size']
        for col in COLORS:
            grp = [d for d in dets if d['color'] == col and not d.get('hinted') and d.get('level') == 1
                   and all(k in d.get('alt', {}) for k in (1, 2, 3))]
            if len(grp) < 6:
                continue
            spread, centre_ = {}, {}
            for lv in (1, 2, 3):
                P = np.array([d['alt'][lv] for d in grp])
                centre_[lv] = np.median(P, axis=0)
                spread[lv] = float(np.median(np.linalg.norm(P - centre_[lv], axis=1)))
            best_lv = min((2, 3), key=lambda lv: spread[lv])
            if not (spread[1] > 0.012 and spread[best_lv] < 0.55 * spread[1]):
                continue
            under = [o for o in dets if o['color'] in COLORS and o['color'] != col
                     and np.linalg.norm(np.asarray(o['p'][:2]) - centre_[best_lv]) < 0.03]
            if len(under) < 3:
                continue
            for d in grp:
                d['p'] = np.array([d['alt'][best_lv][0], d['alt'][best_lv][1], fz_ + (best_lv - 0.5) * cs_])
                d['level'] = best_lv
            notes.append(f'{col} is on top of another cube (level {best_lv}): its detections agree to '
                         f'{spread[best_lv] * 1000:.0f} mm there, {spread[1] * 1000:.0f} mm at desk level')

    def _conf_ok(self, c):
        """A cube cluster counts if YOLO is confident, or it was seen many times with modest confidence
        (a real cube in poor light: 16 hits at 0.43; a phantom: a few hits at 0.3)."""
        return c['conf'] >= self.p['min_cube_conf'] or (c['n'] >= self.p['sure_hits']
                                                        and c['conf'] >= self.p['min_cube_conf_many'])

    def _cluster(self, dets, min_hits):
        """Greedy per-colour clustering -> [{'color', 'p', 'conf', 'n', 'yaw'}]."""
        out = []
        for col in set(d['color'] for d in dets):
            pts = [d for d in dets if d['color'] == col]
            clusters = []
            for d in pts:
                for c in clusters:
                    if np.linalg.norm(c['sum'][:2] / c['n'] - d['p'][:2]) < self.p['cluster_dist']:
                        c['sum'] += d['p']
                        c['n'] += 1
                        c['conf'] = max(c['conf'], d['conf'])
                        c['members'].append(d)
                        break
                else:
                    clusters.append({'sum': d['p'].copy(), 'n': 1, 'conf': d['conf'], 'members': [d]})
            for c in clusters:
                if c['n'] >= min_hits:
                    P = np.array([m['p'] for m in c['members']])
                    yaws = [m['yaw'] for m in c['members'] if m['yaw'] is not None]
                    out.append({'color': col, 'p': np.median(P, axis=0), 'conf': c['conf'], 'n': c['n'],
                                'yaw': float(np.median(yaws)) if yaws else None})
        return out

    def _call_vlm(self, zone, mode=''):
        """mode 'pictures': only the zone picture is wanted (Gemini, else the local detector)."""
        if not self.vlm.wait_for_service(timeout_sec=2.0):
            return None, '/vlm/detect not available'
        req = SetString.Request()
        req.data = (zone or '') + (f' {mode}' if mode else '')
        fut = self.vlm.call_async(req)
        t_end = _now() + self.p['vlm_timeout']
        while not fut.done() and _now() < t_end:
            self._sleep(0.05)
        if not fut.done() or fut.result() is None:
            return None, 'vlm timeout'
        res = fut.result()
        dets = None
        try:
            dets = json.loads(res.message)
        except ValueError:
            pass
        return dets, (f'{len(dets)} vlm detections' if isinstance(dets, list) else res.message[:120]) \
            if res.success else f'vlm failed: {res.message[:120]}'

    @staticmethod
    def _button_hits(cube_dets, vlm_dets, q):
        """Base-frame xy of red cube detections whose image point falls inside a VLM 'button' box (+15 %)."""
        boxes = []
        for d in vlm_dets if isinstance(vlm_dets, list) else []:
            b = d.get('box_2d') if isinstance(d, dict) else None
            if 'button' in str(d.get('label', '')) and isinstance(b, (list, tuple)) and len(b) == 4:
                y0, x0, y1, x1 = (float(v) for v in b)
                mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
                boxes.append(((x0 - mx) * arm.CAM_W / 1000, (y0 - my) * arm.CAM_H / 1000,
                              (x1 + mx) * arm.CAM_W / 1000, (y1 + my) * arm.CAM_H / 1000))
        out = []
        for c in cube_dets:
            if c['color'] != 'red' or not boxes:
                continue
            uv = arm.project(q, c['p'])
            if uv is not None and any(a <= uv[0] <= b and c0 <= uv[1] <= d0 for a, c0, b, d0 in boxes):
                out.append(np.asarray(c['p'][:2], float))
        return out

    def _publish(self, dets):
        if dets:
            self.det_pub.publish(String(data=dumps(dets)))

    # ======================= motion =======================
    def _duration(self, q0, q1, min_d=1.0, max_d=3.0):
        dp = np.abs(arm.q_to_pulses(q1) - arm.q_to_pulses(q0)).max() if q0 is not None else 1000
        return float(np.clip(dp / 250.0, min_d, max(max_d, min_d)))

    def _move(self, q, min_d=1.0, check_path=True):
        """Move servos 1-5 to q with a collision-checked joint-space path (via the 'far' look pose if
        the direct path is not clear). Raises RuntimeError (caught by callers) if not safe."""
        if not arm.in_limits(q, 0, 1000):
            raise RuntimeError(f'pose out of servo limits: {arm.q_to_pulses(q).tolist()}')
        cur = self.io.joints()
        if cur is None:
            raise RuntimeError('no joint state (/controller_manager/joint_states or servo read)')
        legs = [q]
        if check_path:
            ok, why = arm.path_free(cur, q)
            if not ok:
                via = self._look_q('far')
                if arm.path_free(cur, via)[0] and arm.path_free(via, q)[0]:
                    legs = [via, q]
                else:
                    raise RuntimeError(f'no collision-free path ({why})')
        for target in legs:
            self.check_abort()
            d = self._duration(cur, target, min_d)
            self.io.move_q(target, d)
            cur = target

    def _gripper(self, pulse, d=0.8):
        self.check_abort()
        self.io.gripper(pulse, d)

    def at_default(self, tol=3):
        """True if the last commanded servos 1-5 are within tol pulses of DEFAULT_PULSES (None: unknown)."""
        q = self.io.joints()
        if q is None:
            return None
        return bool(np.abs(arm.q_to_pulses(q) - np.asarray(DEFAULT_PULSES)).max() <= tol)

    def arm_default(self, arg='', zone=None):
        """Servos 1-5 to the default (zone / vendor startup) pose with a collision-checked path; no-op if
        already there. The gripper is not touched."""
        try:
            if self.at_default():
                return True, 'arm already in default pose'
            self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
            return True, 'arm in default pose'
        except Exception as e:
            return False, f'arm_default: {e}'

    # ======================= world model helpers =======================
    def _zone(self, zone):
        return zone if zone is not None else (getattr(self.node, 'docked_at', None) or '')

    def _items(self, label=None, zone=None):
        items = (self.world or {}).get('items', []) if isinstance(self.world, dict) else []
        out = [i for i in items if i.get('x') is not None and (label is None or i.get('label') == label)]
        if zone:
            inz = [i for i in out if i.get('zone') == zone]
            if inz or label is None:
                out = inz
        return out

    def _nearest(self, items, Tbm):
        """Nearest item to the arm (base frame), with its base-frame position."""
        best = None
        for it in items:
            pb = self._apply(Tbm, [it['x'], it['y'], it.get('z') or 0.0])
            d = math.hypot(pb[0] - 0.25, pb[1])
            if best is None or d < best[0]:
                best = (d, it, pb)
        return (best[1], best[2]) if best else (None, None)

    def _level(self, z):
        """Stack level of a cube from its centre z (1 = on the floor, 2 = on one cube, ...)."""
        if z is None:
            return 1
        fz, cs = self.p['floor_z'], self.p['cube_size']
        return int(np.clip(round((float(z) - fz) / cs + 0.5), 1, 3))   # 3 cubes in the arena

    def _cubes_on_top(self, item):
        """World-model cubes sitting on ``item`` (xy within on_top_xy, centre >= half a cube higher)."""
        z0 = item.get('z') if item.get('z') is not None else self.p['floor_z'] + self.p['cube_size'] / 2
        out = []
        for o in self._items():
            if o is item or not str(o.get('label', '')).startswith('cube_') or o.get('label') == item.get('label'):
                continue
            if math.hypot(o['x'] - item['x'], o['y'] - item['y']) < self.p['on_top_xy'] and \
                    (o.get('z') or 0.0) > z0 + self.p['cube_size'] / 2:
                out.append(o)
        return out

    def _stack_hints(self, Tbm):
        """[(color, xy_base, level)] for world-model cubes above the floor (towers)."""
        hints = []
        for it in self._items():
            lab = str(it.get('label', ''))
            if lab.startswith('cube_') and self._level(it.get('z')) > 1:
                pb = self._apply(Tbm, [it['x'], it['y'], it.get('z') or 0.0])
                hints.append((lab[5:], pb[:2], self._level(it.get('z'))))
        return hints

    def _closeup(self, p_base, color=None, level=1):
        """Look at p_base from close by; return the matching detection (base frame) or None.
        level = known stack level of the cube (its ray is intersected with that top plane)."""
        q = arm.closeup_pose(p_base)
        if q is None:
            return None, 'no close-up pose'
        self._move(q, 1.0)
        hints = [(color, np.asarray(p_base[:2], float), level)] if level > 1 else []
        dets = self.collect_cubes(hints=hints)
        cand = [d for d in dets if (color is None or d['color'] in (color, None))
                and np.linalg.norm(d['p'][:2] - p_base[:2]) < self.p['closeup_match']]
        if not cand:
            return None, f'close-up had {len(dets)} cube detections, none {color or ""} near the estimate'
        # prefer coloured detections of the right colour, then the median of the nearest cluster
        cl = self._cluster(cand, 1)
        cl.sort(key=lambda c: (-c['n'], np.linalg.norm(c['p'][:2] - p_base[:2])))
        best, extra = cl[0], ''
        col = color or best.get('color')
        if self.p['cv_yaw'] and col in COLORS:
            yaw_cv, why = self._cv_yaw(best['p'], col, level)
            y_yolo = best.get('yaw')
            self.log.info(f'[yaw] {col}: image {None if yaw_cv is None else round(math.degrees(yaw_cv))} deg ({why}), '
                          f'yolo {None if y_yolo is None else round(math.degrees(y_yolo))} deg')
            if yaw_cv is not None:
                yaw_use, src = yaw_cv, 'image'
                if y_yolo is not None:
                    dlt = (y_yolo - yaw_cv + math.pi / 4) % (math.pi / 2) - math.pi / 4
                    if abs(dlt) < math.radians(15):   # agree (mod 90): average them
                        yaw_use = (yaw_cv + dlt / 2 + math.pi / 4) % (math.pi / 2) - math.pi / 4
                        src = 'image+yolo'
                best = dict(best, yaw=yaw_use)
                extra = f', yaw {math.degrees(yaw_use):.0f} deg from {src}'
        if col in COLORS:
            # second opinion on the POSITION (colour blob, no YOLO): logged always, used by pick's retry
            pc, why = self._cv_top_center(best['p'], col, level, best.get('yaw'))
            if pc is not None:
                dv = pc - best['p'][:2]
                self.log.info(f'[pos] {col}: yolo ({best["p"][0]:.3f}, {best["p"][1]:.3f}), image ({pc[0]:.3f}, '
                              f'{pc[1]:.3f}): {np.linalg.norm(dv) * 1000:.0f} mm apart ({why})')
                best = dict(best, p_img=np.array([pc[0], pc[1], best['p'][2]]))
            else:
                self.log.info(f'[pos] {col}: no image position ({why})')
        return best, f'close-up {best["n"]} hits' + extra

    def _zone_spots(self):
        """Candidate put-down spots on the zone desk (base frame), arm sweet spot first."""
        fz = self.p['floor_z']
        cands = [np.array([x, y, fz]) for x in np.arange(0.20, 0.34, 0.02) for y in np.arange(-0.16, 0.17, 0.04)]
        cands.sort(key=lambda c: math.hypot(c[0] - 0.25, c[1]))
        return cands

    def _level_offset(self, level):
        return np.asarray(self.p.get(f'grasp_offset_l{int(level)}', [0.0, 0.0, 0.0]), float)

    def _plan_vertical(self, p_low, up, yaw=None, q5=None, raw=False):
        """(q_pre, q_low) with the same tilt, tool down; or (None, reason)."""
        p_low = np.asarray(p_low, float).copy()
        if raw:
            pass
        elif self.calib:
            p_low = self._calib_apply(p_low)
        else:
            r = math.hypot(p_low[0], p_low[1])
            if r > 0.05 and self.p['reach_dr']:
                p_low[:2] *= (r + self.p['reach_dr']) / r
        q_low, tilt = arm.ik_down(p_low, yaw=yaw, q5=q5)
        if q_low is None:
            return None, f'unreachable ({tilt}) at base ({p_low[0]:.3f}, {p_low[1]:.3f}, {p_low[2]:.3f})'
        p_pre = np.asarray(p_low) + [0, 0, up]
        q_pre, _ = arm.ik_down(p_pre, tilts=(tilt, ) + tuple(t for t in (0, 10, 20, 30, 40, 50) if t != tilt),
                               yaw=yaw, q5=q_low[4])
        if q_pre is None:
            return None, f'pre-pose above ({p_low[0]:.3f}, {p_low[1]:.3f}) unreachable'
        ok, why = arm.path_free(q_pre, q_low)
        if not ok:
            return None, f'approach path blocked: {why}'
        return (q_pre, q_low), f'tilt {tilt} deg'

    def _gripper_held(self):
        """(held, reading). The reading only means something after WE commanded the gripper closed:
        an idle/half-open gripper (e.g. 500 after init) also reads < GRIPPER_HELD_MAX."""
        g = self.io.gripper_read()
        if self.io.grip_cmd is None or self.io.grip_cmd < arm.GRIPPER_CLOSE:
            return False, g
        if g is None:
            return None, None
        return (arm.GRIPPER_EMPTY_MIN < g < arm.GRIPPER_HELD_MAX), g

    # ======================= skills =======================
    def _locked(self, fn, *a, **k):
        if not self.lock.acquire(blocking=False):
            return False, 'arm busy (another manipulation skill is running)'
        try:
            return fn(*a, **k)
        except Exception as e:
            self.log.error(f'{fn.__name__}: {type(e).__name__}: {e}')
            return False, f'{fn.__name__}: {type(e).__name__}: {e}'
        finally:
            self.lock.release()

    def scan_zone(self, arg='', zone=None):
        return self._locked(self._scan_zone, arg, zone)

    # ======================= arm calibration =======================
    # Commanded fingertip position != real position by 2-4 cm and it depends on where (and how high).
    # /skill/arm_calib (scripts/arm_calib.py): hover the closed gripper over a point at stack level L,
    # the user jogs it until the fingertips just touch the top of an L-cube stack and slides the stack
    # centred under it; the close-up camera (same look as pick) measures the real xy, the real z is the
    # stack top. Points: [cmd_x, cmd_y, cmd_z, real_x, real_y, real_z] (base frame). Map = 3D affine
    # (real -> cmd) + damped inverse-distance residuals. Old 2D files ([cmd_x, cmd_y, real_x, real_y])
    # still load (xy only, z from z_sag_per_m).
    def _load_calib(self):
        path = os.path.expanduser(str(self.p.get('arm_calib_file') or ''))
        self.calib = None
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    c = yaml.safe_load(f) or {}
                pts = c.get('points') or []
                if pts:
                    c['dim'] = 3 if len(pts[0]) == 6 else 2
                    self.calib = c
                    self.log.info(f'arm calibration: {len(pts)} {c["dim"]}D points from {path} (reach_dr ignored)')
                    self.calib_cam_fix = [float(v) for v in c.get('cam_fix', [0.0, 0.0, 0.0, 0.0])]
            except Exception as e:
                self.log.error(f'arm calibration {path}: {e}')

    def _calib_apply(self, p):
        """Wanted (real) fingertip xyz -> xyz to command."""
        p = np.asarray(p, float).copy()
        if self.calib.get('dim', 2) == 2:
            r_w = math.hypot(p[0], p[1])
            p[:2] = self._calib_cmd(p[:2])
            p[2] += self.p['z_sag_per_m'] * max(0.0, r_w - self.p['z_sag_r0'])
            return p
        P = np.asarray(self.calib['points'], float)
        C, A = P[:, :3], P[:, 3:6]
        zs = np.unique(np.round(A[:, 2], 3))
        cols = [0, 1, 2] if len(zs) >= 2 else [0, 1]     # one level only: z not observable -> keep offset
        X = np.hstack([A[:, cols], np.ones((len(A), 1))])
        M, *_ = np.linalg.lstsq(X, C, rcond=None)
        base = np.append(p[cols], 1.0) @ M
        if len(zs) < 2:
            base[2] = p[2] + float(np.mean(C[:, 2] - A[:, 2]))
        res = (C - X @ M) * float(self.p['calib_residual_weight'])
        d = np.linalg.norm((A - p) * [1, 1, 2], axis=1)   # residuals are local: same level counts more
        if d.min() < 1e-6:
            return base + res[d.argmin()]
        w = 1.0 / d ** 2
        return base + (w[:, None] * res).sum(0) / w.sum()

    def _calib_cmd(self, xy):
        """2D files: wanted (real) fingertip xy -> xy to command."""
        P = np.asarray(self.calib['points'], float)
        C, A = P[:, :2], P[:, 2:4]
        xy = np.asarray(xy, float)
        if len(P) >= 4:
            X = np.hstack([A, np.ones((len(A), 1))])
            M, *_ = np.linalg.lstsq(X, C, rcond=None)
            base = np.append(xy, 1.0) @ M
            res = C - X @ M
        else:
            base = xy + (C - A).mean(0)
            res = (C - A) - (C - A).mean(0)
        res = res * float(self.p['calib_residual_weight'])
        d = np.linalg.norm(A - xy, axis=1)
        if d.min() < 1e-6:
            return base + res[d.argmin()]
        w = 1.0 / d ** 2
        return base + (w[:, None] * res).sum(0) / w.sum()

    def _calib_partial_path(self):
        return os.path.expanduser(str(self.p['arm_calib_file'])).replace('.yaml', '_partial.yaml')

    def _calib_save_partial(self):
        """Every measured point goes to disk at once (a crash lost a whole level on 2026-12-05)."""
        try:
            with open(self._calib_partial_path(), 'w') as f:
                yaml.safe_dump({'points': self._calib_new, 'levels': self._calib_lv,
                                'note': 'arm_calib in progress; arm_calib.py --resume continues from here'}, f)
        except Exception as e:
            self.log.error(f'arm_calib partial save: {e}')

    def arm_calib(self, arg='', zone=None):
        return self._locked(self._arm_calib, arg, zone)

    def _calib_goto(self, x, y, z, level, first):
        p = np.array([x, y, z])
        plan, msg = self._plan_vertical(p, 0.05, q5=0.0, raw=True)
        if plan is None:
            return False, msg
        if first:
            self._gripper(self._calib_grip)
            self._move(plan[0], 1.2)
        self._move(plan[1], 1.2 if first else 0.6, check_path=False)
        self._calib_hover = {'x': x, 'y': y, 'z': z, 'q_pre': plan[0], 'level': level}
        return True, msg

    def _arm_calib(self, arg, zone):
        a = arg.split()
        cmd = a[0] if a else 'status'
        if cmd in ('hover', 'measure') and self.detector_down():
            return False, self.detector_down()     # before the user jogs anything
        fz, cs = self.p['floor_z'], self.p['cube_size']
        # reference height = the grasp pose of the TOP cube of an L stack: fingertips grasp_height above
        # its bottom face. The gripper is open just wider than a cube; the user puts the stack in it.
        if cmd == 'hover':                 # hover x y [level]: start 10 mm above the grasp height
            x, y = float(a[1]), float(a[2])
            lv = int(a[3]) if len(a) > 3 else 1
            if not hasattr(self, '_calib_grip'):
                self._calib_grip = int(self.p['calib_grip_pulse'])
            z = fz + (lv - 1) * cs + self.p["grasp_height"] + 0.006
            ok, msg = self._calib_goto(x, y, z, lv, first=True)
            if not ok:
                return False, f'hover ({x:.3f}, {y:.3f}) level {lv}: {msg}'
            return True, (f'hovering at commanded ({x:.3f}, {y:.3f}), ~10 mm above the grasp height of a '
                          f'{lv}-cube stack, gripper {self._calib_grip}: put the stack in, jog to grasp height')
        if cmd == 'jog':                   # jog dz_mm
            h = self._calib_hover
            if h is None:
                return False, 'hover first'
            z = h['z'] + float(a[1]) / 1000.0
            top = fz + (h['level'] - 1) * cs + self.p['grasp_height']   # the grasp height
            if not (top - 0.03 <= z <= top + 0.05):
                return False, f'jog limit (fingertips would be {(z - top) * 1000:+.0f} mm from the grasp height command)'
            ok, msg = self._calib_goto(h['x'], h['y'], z, h['level'], first=False)
            if not ok:
                return False, f'jog: {msg}'
            return True, f'commanded fingertips {(z - top) * 1000:+.0f} mm vs grasp height'
        if cmd == 'grip':                  # grip +N / -N pulses (bigger = more closed)
            self._calib_grip = int(np.clip(getattr(self, '_calib_grip', self.p['calib_grip_pulse']) + int(a[1]),
                                           arm.GRIPPER_OPEN, arm.GRIPPER_CLOSE - 30))
            self._gripper(self._calib_grip, 0.4)
            return True, f'gripper {self._calib_grip}'
        if cmd == 'measure':
            h = self._calib_hover
            if h is None:
                return False, 'hover first'
            x, y, lv = h['x'], h['y'], h['level']
            self._gripper(arm.GRIPPER_OPEN, 0.6)    # let go of the cube before lifting
            pre, _ = arm.ik_down(np.array([x, y, h['z'] + 0.05]), q5=0.0)
            self._move(pre if pre is not None else h['q_pre'], 1.0, check_path=False)
            top = fz + (lv - 1) * cs + self.p['grasp_height']   # real fingertip z = grasp height
            q = arm.closeup_pose(np.array([x, y, fz + (lv - 1) * cs]))
            if q is None:
                return False, 'no close-up pose'
            self._move(q, 1.0)
            hints = [(c, np.array([x, y]), lv) for c in COLORS] if lv > 1 else []
            dets = [d for d in self.collect_cubes(hints=hints) if np.linalg.norm(d['p'][:2] - [x, y]) < 0.07]
            if not dets:
                return False, 'no cube seen within 7 cm of the hover point'
            # the top cube: highest detections first (hint-matched), then the biggest cluster
            cl = self._cluster(dets, 1)
            cl.sort(key=lambda c: (-round(c['p'][2], 2), -c['n']))
            act = cl[0]['p'][:2]
            pt = [round(x, 4), round(y, 4), round(h['z'], 4), round(float(act[0]), 4), round(float(act[1]), 4),
                  round(top, 4)]
            self._calib_new.append(pt)
            self._calib_lv.append(lv)
            self._calib_hover = None
            self._calib_save_partial()
            e = np.array(pt[3:6]) - pt[0:3]
            return True, (f'point {len(self._calib_new)} (level {lv}): commanded ({x:.3f}, {y:.3f}, {h["z"]:.3f}) -> '
                          f'real ({act[0]:.3f}, {act[1]:.3f}, {top:.3f} grasp z): error forward {e[0] * 1000:+.0f}, '
                          f'left {e[1] * 1000:+.0f}, up {e[2] * 1000:+.0f} mm ({cl[0]["n"]} hits)')
        if cmd == 'save':
            if len(self._calib_new) < 4:
                return False, f'only {len(self._calib_new)} points; need >= 4'
            path = os.path.expanduser(str(self.p['arm_calib_file']))
            keep, dropped = calib_inliers(self._calib_new)
            pts = [self._calib_new[i] for i in keep]
            if len(pts) < 4:
                return False, f'only {len(pts)} consistent points; need >= 4'
            with open(path, 'w') as f:
                yaml.safe_dump({'table_height': self.table_height, 'stamp': time.strftime('%Y-%m-%d %H:%M'),
                                'cam_fix': [round(v, 5) for v in arm.cam_fix()],
                                'points': pts,
                                'dropped': [self._calib_new[i] for i, _ in dropped],
                                'note': 'cmd_x, cmd_y, cmd_z, real_x, real_y, real_z (base_footprint, m); '
                                        'real z = grasp height of the top cube (bottom + grasp_height). '
                                        'dropped = points the others contradict (bad camera measure)'}, f)
            self._load_calib()
            fit = [np.linalg.norm(self._calib_apply(pt[3:6]) - pt[0:3]) for pt in pts]
            drop_txt = ''.join(f'; DROPPED point {i + 1} ({e * 1000:.0f} mm from what the others predict)'
                               for i, e in dropped)
            return True, (f'saved {len(pts)} points to {path} '
                          f'(fit residual mean {np.mean(fit) * 1000:.1f} mm, max {max(fit) * 1000:.1f} mm{drop_txt})')
        if cmd == 'clear':
            self._calib_new, self._calib_lv = [], []
            return True, 'session points cleared (saved file untouched)'
        if cmd == 'resume':                # reload the points measured before a crash
            path = self._calib_partial_path()
            if not os.path.exists(path):
                return False, f'no {path}'
            with open(path) as f:
                c = yaml.safe_load(f) or {}
            self._calib_new, self._calib_lv = list(c.get('points') or []), list(c.get('levels') or [])
            done = [[round(pt[0], 3), round(pt[1], 3), lv] for pt, lv in zip(self._calib_new, self._calib_lv)]
            return True, json.dumps(done)
        if cmd == 'off':
            self.calib = None
            return True, 'calibration disabled until restart (reach_dr used)'
        return True, (f'{len(self._calib_new)} new points; loaded file: '
                      f'{len(self.calib["points"]) if self.calib else 0} points')

    def pick(self, arg, zone=None):
        return self._locked(self._pick, arg, zone)

    def place_on(self, arg, zone=None):
        return self._locked(self._place_on, arg, zone)

    def press_button(self, arg='', zone=None):
        return self._locked(self._press_button, arg, zone)

    # ---------------- scan_zone ----------------
    def _scan_zone(self, arg, zone):
        # 'explore' = the mission's first look at a zone: the arena starts with AT MOST ONE cube per desk
        # (user rule, 12-08), so only the best-supported cube is kept (phantoms next to a real cube go).
        words = (arg or '').split()
        explore, detail = 'explore' in words, 'detail' in words
        quick = 'quick' in words or detail          # both: Gemini once (at 'near'), no wall-picture look
        arg = ' '.join(w_ for w_ in words if w_ not in ('explore', 'quick', 'detail'))
        zone = self._zone(zone or (arg or None))
        self._set_support(zone)
        if self.detector_down():
            return False, self.detector_down()
        self.set_anchor()          # this desk's map <- odom is frozen until the next goto
        Tmb = self.T_map_base()
        if Tmb is None:
            return False, 'no TF map <- base_footprint (is navigation/AMCL running?)'
        notes, dets, button_xy, hole_seen, box_seen = [], [], [], False, False
        was_box_scan = self.zone_surface.get(zone or '_here') == 'box'
        hints = self._stack_hints(np.linalg.inv(Tmb))
        for name in (DETAIL_SEQUENCE if detail else QUICK_SEQUENCE if quick else SCAN_SEQUENCE):
            self.check_abort()
            if name == 'front' and getattr(self, 'on_box_zone', False):
                continue                       # low look: the gripper would be in the box
            try:
                self._move(self._look_q(name), 1.2)
            except RuntimeError as e:
                notes.append(f'{name}: skipped ({e})')
                continue
            if name == 'wide' and not self.dry_run and self.table_height > 0.02:
                # From the rest pose, BEFORE any low look: is the hole box on this desk? Then every later look of
                # this scan is done from higher up (the low ones drive the gripper into the box).
                self._sleep(self.p['settle'])
                box_seen, bmsg = self._box_in_view()
                was_box = self.zone_surface.get(zone or '_here') == 'box'
                # (For 80 minutes on 2026-12-18 a rule here said "the lidar sees the back wall -> no box". At the REAL
                # box desk it fired: the points it counted from the staging spot were the rotated desk's own front,
                # 26 cm ahead; the scan then used the low looks and the gripper hit the box. Removed.)
                if box_seen and not was_box:
                    # 2026-12-18: something dark on a plain desk (a sleeve or hand in view) passed for the opening;
                    # the cube was then handled 6 cm too high. Past scans: the real box had the dark opening AND
                    # Gemini's "hole" 43 times of 44; each false alarm had only ONE of the two. So a box is new
                    # here only when Gemini, asked on this same view, also sees a hole. No answer from Gemini =
                    # box (the raised looks are the safe ones).
                    vd0, m0 = self._call_vlm(zone)
                    if isinstance(vd0, list) and not any(isinstance(d_, dict) and d_.get('label') == 'hole' for d_ in vd0):
                        box_seen = False
                        notes.append(f'a dark shape was seen from the rest pose ({bmsg}) but Gemini sees no hole: not the hole box')
                    elif isinstance(vd0, list):
                        hole_seen = True
                if box_seen:
                    notes.append(f'hole box seen from the rest pose ({bmsg}): scanning from higher up')
                    self.zone_surface[zone or '_here'] = 'box'
                    self._set_support(zone)
                elif was_box:
                    # The box was here at the last scan and its opening is not in view now. 2026-12-18 12:04: the
                    # red cube sat WEDGED ON the opening, Gemini saw no hole, the desk was declared plain and this
                    # scan went on with the LOW looks over the box. A known box desk is scanned from above; whether
                    # it still is one is decided at the end of the scan.
                    notes.append('the opening is not in view (covered?): still scanning from higher up')
            got = []
            if name in CUBE_LOOKS or name in VLM_LOOKS:
                got = self.collect_cubes(hints=hints)
                dets += got
            if name in PICTURE_LOOKS:
                _, m = self._call_vlm(zone, 'pictures')
                notes.append(f'{name}: {m}')
            if name in VLM_LOOKS:      # also at the rest pose in a quick scan: only from there is the button far enough
                #                        for the depth camera, i.e. gets a POSITION (12-12: "no button in the world model")
                vd, m = self._call_vlm(zone)
                notes.append(f'{name}: {m}')
                if isinstance(vd, list) and any(isinstance(d_, dict) and d_.get('label') == 'hole' for d_ in vd):
                    hole_seen = True
                # YOLO calls the red BUTTON a Red_Cube (hardware 12-08: blue got stacked on the button).
                # Same arm pose, same image: a red detection inside Gemini's button box is the button.
                bt = self._button_hits(got, vd, self._look_q(name))
                if bt:
                    button_xy += bt
                    notes.append(f'{name}: {len(bt)} red detection(s) inside the button box: ignored')
        # scanning with a cube in the gripper (first close look at a zone the robot arrives at carrying one):
        # there is one cube per colour, so anything of the held colour is the cube in the hand, not on the desk
        if self.holding in COLORS:
            n0 = len(dets)
            dets = [d for d in dets if d['color'] != self.holding]
            if n0 != len(dets):
                notes.append(f'{n0 - len(dets)} {self.holding} detection(s) ignored: that cube is in the gripper')
        if zone and button_xy:
            self.button_seen[zone] = [tuple(self._apply(Tmb, [b[0], b[1], 0.0])[:2]) for b in button_xy]
        # Drop every red detection AT the button BEFORE the per-colour choice below: the big red button gets
        # more hits than a real red cube, won "the one red cube" and was then filtered, so the real red cube
        # (e.g. stacked on blue next to the button) vanished from the scan (hardware 12-08).
        Tbm0 = np.linalg.inv(Tmb)
        at_button = list(button_xy)
        at_button += [self._apply(Tbm0, [float(b_['x']), float(b_['y']), 0.0])[:2] for b_ in self._items('button', zone)
                      if b_.get('zone') == zone or not zone]
        at_button += [self._apply(Tbm0, [x, y, 0.0])[:2] for x, y in self.button_seen.get(zone, [])]
        if at_button:
            n0 = len(dets)
            dets = [d for d in dets if not (d['color'] == 'red' and min(
                np.linalg.norm(np.asarray(d['p'][:2]) - b) for b in at_button) < self.p['button_reject_dist'])]
            if n0 != len(dets):
                notes.append(f'{n0 - len(dets)} red detection(s) at the button ignored')
        # Is the hole box on this desk? ONLY if Gemini saw a hole in this scan. Not the lidar ("no back wall" also
        # means "view blocked": 12-10 run 1) and not the depth camera's absolute heights (they read 5-8 cm high on
        # the real robot: 12-10 run 2 "found" a box on all three desks, the button was then pressed 8 cm too high).
        # There is ONE hole box in the arena. If it is already known in ANOTHER zone, a "hole" Gemini reports in a
        # close look here is something else (2026-12-17 20:59, zone_2: a screw recess in the desk top; the red cube
        # was then treated as standing on a 6 cm box and "place_on cube_red" was out of reach). The black opening
        # seen from the rest pose (box_seen) still counts.
        if hole_seen and not box_seen and self.zone_surface.get(zone or '_here') != 'box' and not self.dry_run:
            # Gemini alone, on a desk not known as the box desk, with no black opening seen from the rest pose:
            # 8 past cases, 7 of them false (screw recess in the desk top; 12-18 zone_2: the blue cube was grabbed
            # at 6 cm above the desk, twice). Not believed.
            hole_seen = False
            notes.append('Gemini reports a hole, but no black opening was seen from the rest pose: ignored')
            try:
                if zone and self.wm_remove.service_is_ready():
                    self.wm_remove.call_async(SetString.Request(data=f'{zone}:hole'))
            except Exception:  # noqa: BLE001
                pass
        if hole_seen and not box_seen and zone:
            w_items = (self.world or {}).get('items', []) if isinstance(self.world, dict) else []
            other = next((it.get('zone') for it in w_items if it.get('label') == 'hole' and it.get('zone')
                          and it.get('zone') != zone), None)
            other = other or next((z_ for z_, k_ in self.zone_surface.items() if k_ == 'box' and z_ not in (zone, '_here')), None)
            if other:
                hole_seen = False
                notes.append(f'Gemini reports a hole here, but the hole box is in {other}: ignored')
                try:      # the VLM node has already put that "hole" into the world model: take it out again
                    if self.wm_remove.service_is_ready():
                        self.wm_remove.call_async(SetString.Request(data=f'{zone}:hole'))
                except Exception:  # noqa: BLE001
                    pass
        if not self.dry_run:
            if not zone:
                notes.append('robot is NOT at a recorded zone pose (moved by hand, or the map position has wandered): '
                             'items are not assigned to a zone')
            # a known box desk stays one when a cube stands where its opening is (wedged on it, or just put there)
            covered = False
            if was_box_scan and not (hole_seen or box_seen):
                hp = next(((float(i_['x']), float(i_['y'])) for i_ in self._items() if i_.get('label') == 'hole'
                           and i_.get('zone') == zone and i_.get('x') is not None), None)
                if hp is not None:
                    hb = self._apply(np.linalg.inv(Tmb), [hp[0], hp[1], 0.0])
                    covered = any(d_['color'] in COLORS and np.linalg.norm(np.asarray(d_['p'])[:2] - hb[:2]) < 0.07 for d_ in dets)
                if covered:
                    notes.append('a cube stands on the opening: still the hole-box desk')
                else:
                    notes.append('no hole box in view any more: plain desk')
            self.zone_surface[zone or '_here'] = 'box' if (hole_seen or box_seen or covered) else 'desk'
            self._set_support(zone)
            if hole_seen:
                notes.append('Gemini sees a hole: this desk carries the hole box, cubes here stand on the box top')
        self._infer_levels(dets, notes)
        cubes = self._cluster([d for d in dets if d['color'] in COLORS], self.p['min_hits'])
        # the SAME cube under two colour labels (hardware 12-08: the red cube read half 'red', half
        # 'green', each with low confidence, and the scan ended with no cube at all): clusters of different
        # colours at one spot and height are one cube -> the stronger label takes all the hits
        cubes.sort(key=lambda c: -c['n'] * c['conf'])
        merged = []
        for c in cubes:
            same = next((m for m in merged if m['color'] != c['color']
                         and np.linalg.norm(m['p'][:2] - c['p'][:2]) < 0.03 and abs(m['p'][2] - c['p'][2]) < 0.015), None)
            if same is None:
                merged.append(dict(c))
            else:
                notes.append(f"{c['n']} '{c['color']}' detections on the {same['color']} cube counted as {same['color']}")
                same['n'] += c['n']
                same['conf'] = max(same['conf'], c['conf'])
        cubes = merged
        # one cube per colour: keep the best-supported cluster (looks from different poses disagreed by
        # ~5 cm on the robot and made two 'cube_red's)
        best = {}
        for c in cubes:
            if c['color'] not in best or c['n'] > best[c['color']]['n']:
                best[c['color']] = c
        cubes = list(best.values())
        if explore and len(cubes) > 1:
            okc = [c for c in cubes if self._conf_ok(c)
                   and math.hypot(c['p'][0], c['p'][1]) <= self.p['max_cube_range']] or cubes
            keep = max(okc, key=lambda c: c['n'] * c['conf'])
            notes.append('one cube per desk at the start: kept ' + keep['color'] + ', ignored '
                         + ', '.join(f"{c['color']} ({c['n']} hits, conf {c['conf']:.2f})" for c in cubes if c is not keep))
            cubes = [keep]
        # a cube can only be at level k if k-1 other cubes are under it (this scan or the world model)
        fz, cs = self.p['floor_z'], self.p['cube_size']
        known = [(c['color'], c['p'][:2]) for c in cubes]
        Tbm_ = np.linalg.inv(Tmb)
        for it in self._items():
            lab = str(it.get('label', ''))
            if lab.startswith('cube_') and not it.get('in_hole'):
                known.append((lab[5:], self._apply(Tbm_, [it['x'], it['y'], it.get('z') or fz])[:2]))
        for c in cubes:
            lv = self._level(c['p'][2])
            if lv > 1:
                under = {col for col, xy in known if col != c['color']
                         and np.linalg.norm(np.asarray(xy) - c['p'][:2]) < 0.04}
                if len(under) < lv - 1:
                    notes.append(f'{c["color"]} looked like level {lv} with {len(under)} cube(s) under it: level {len(under) + 1}')
                    c['p'] = c['p'].copy()
                    c['p'][2] = fz + (len(under) + 0.5) * cs
        uncolored = sum(1 for d in dets if d['color'] not in COLORS)
        out = []
        # the YOLO model also fires on the RED BUTTON as Red_Cube (seen in the sim with the real model):
        # drop red "cubes" where the VLM put the button
        buttons = [(float(b['x']), float(b['y'])) for b in self._items('button', zone)]
        for c in cubes:
            pm = self._apply(Tmb, c['p'])
            if not self._conf_ok(c):
                notes.append(f'{c["color"]} detection conf {c["conf"]:.2f} ({c["n"]} hits) ignored '
                             f'(< {self.p["min_cube_conf"]}, and not {self.p["sure_hits"]}+ hits)')
                continue
            r = math.hypot(c['p'][0], c['p'][1])
            if r > self.p['max_cube_range']:
                # nothing beyond the zone's desk belongs to this zone (real robot: a phantom blue cube
                # 0.9 m away, behind the arena wall)
                notes.append(f'{c["color"]} detection {r:.2f} m away ignored (> {self.p["max_cube_range"]:.2f} m)')
                continue
            if c['color'] == 'red' and any(math.hypot(pm[0] - bx, pm[1] - by) < self.p['button_reject_dist']
                                           for bx, by in buttons):
                notes.append(f'red detection at ({pm[0]:.2f},{pm[1]:.2f}) is the button: ignored')
                continue
            # level_checked: z comes from scan_zone's level logic (stack hints, depth, 'k-1 cubes under it'),
            # so the world model takes it even for a cube we placed (a hand-moved cube kept its old tower z)
            out.append({'label': f'cube_{c["color"]}', 'zone': zone, 'x': round(float(pm[0]), 4),
                        'y': round(float(pm[1]), 4), 'z': round(float(pm[2]), 4),
                        'conf': round(float(c['conf']), 3), 'source': 'yolo', 'level_checked': True,
                        'hits': int(c['n']), 'on_box': bool(self.on_box_zone)})
        # box layout (the lidar no longer sees the back wall: skill_server fine dock): this zone holds the
        # hole box, whether or not Gemini spotted the opening. Publish it at the place the box geometry gives.
        if zone and self.zone_surface.get(zone) == 'box' and self.table_height > 0.02:
            hx = self.p['hole_desk_front_x'] + self.p['hole_from_front']
            top = self.table_height + float(self.p['hole_box_height'])
            pm = self._apply(Tmb, [hx, 0.0, top])
            out.append({'label': 'hole', 'zone': zone, 'x': round(float(pm[0]), 4), 'y': round(float(pm[1]), 4),
                        'z': round(float(pm[2]), 4), 'conf': 0.7, 'source': 'layout'})
            notes.append('hole position taken from the box geometry')
        self._publish(out)
        self.last_scan[zone] = out
        ok_home, m_home = self.arm_default()
        summary = ', '.join(f'{d["label"]}@({d["x"]:.2f},{d["y"]:.2f})' for d in out) or 'no cubes'
        if uncolored:
            notes.append(f'{uncolored} detections without colour ignored (is /yolo_detector/cubes running?)')
        if not ok_home:
            notes.append(m_home)
        return True, f'{zone or "zone?"}: {summary}; ' + '; '.join(notes)

    # ---------------- pick ----------------
    def _pick(self, arg, zone):
        color = arg.lower().replace('cube_', '').strip()
        if color not in COLORS:
            return False, f'unknown colour {arg!r} (red|green|blue)'
        zone = self._zone(zone)
        self._set_support(zone)
        if self.detector_down():
            return False, self.detector_down()
        held, g = self._gripper_held()
        if self.holding or held:
            return False, f'already holding {self.holding or "something"} (gripper {g}); place it first'
        Tmb = self.T_map_base()
        if Tmb is None:
            return False, 'no TF map <- base_footprint'
        Tbm = np.linalg.inv(Tmb)
        item, pb = self._nearest(self._items(f'cube_{color}', zone), Tbm)
        src = 'world model'
        level = 1
        if item is not None:
            above = self._cubes_on_top(item)
            if above:
                return False, (f'{color} cube has {", ".join(o["label"] for o in above)} on top; '
                               f'pick the top cube first')
            level = self._level(item.get('z'))
            if level > 1:
                src += f', stack level {level}'
        if item is None:
            # not in the world model: look ourselves
            self._move(self._look_q('near'), 1.2)
            cl = self._cluster([d for d in self.collect_cubes() if d['color'] == color], 1)
            if not cl:
                self.arm_default()
                return False, f'no {color} cube in the world model or in view; scan_zone first'
            pb, src = cl[0]['p'], 'near look'
        if not (0.12 < pb[0] < 0.45 and abs(pb[1]) < 0.35):
            return False, (f'{color} cube is out of arm reach at base ({pb[0]:.2f}, {pb[1]:.2f}) '
                           f'[zone {item.get("zone") if item else zone}]; goto its zone first')
        fz, cs = self.p['floor_z'], self.p['cube_size']
        bottom = fz + (level - 1) * cs         # from the stack level, not the (noisy) detection z
        off = self._level_offset(level)
        tries = []                             # what each grasp attempt aimed at (for the log / failure text)
        g = pmsg = cmsg = None
        for attempt in range(1, int(self.p['pick_attempts']) + 1):
            self._gripper(arm.GRIPPER_OPEN)
            c, cmsg = self._closeup(pb, color, level)
            yaw = None
            if c is not None:
                delta = np.linalg.norm(c['p'][:2] - pb[:2])
                pb, yaw = c['p'], c['yaw']
                cmsg += f', moved {delta * 100:.1f} cm'
                # 2nd try after a miss: aim at the position from the colour blob instead of YOLO's
                if attempt > 1 and c.get('p_img') is not None:
                    pb = c['p_img']
                    cmsg += ', aiming at the IMAGE position'
            elif self.p['require_closeup']:
                self.arm_default()
                return False, f'{color} cube not confirmed: {cmsg}' + (f' (after a miss: {tries[-1]})' if tries else '')
            p_grasp = np.array([pb[0], pb[1], bottom + self.p['grasp_height']]) + off
            plan, pmsg = self._plan_vertical(p_grasp, self.p['approach'], yaw=yaw, q5=None if yaw is not None else 0.0)
            if plan is None:
                self.arm_default()
                return False, f'pick {color}: {pmsg}'
            q_pre, q_grasp = plan
            q_lift, _ = arm.ik_down(np.array([pb[0], pb[1], max(self.p['lift_z'], p_grasp[2] + 0.08)]),
                                    q5=q_grasp[4])
            self._move(q_pre, 1.2)
            self._move(q_grasp, 1.2, check_path=False)       # path checked in _plan_vertical
            self._gripper(arm.GRIPPER_CLOSE, 1.0)
            self._sleep(0.3)
            held, g = self._gripper_held()
            tries.append(f'try {attempt}: base ({pb[0]:.3f}, {pb[1]:.3f}) z {p_grasp[2]:.3f} level {level} yaw '
                         f'{"-" if yaw is None else round(math.degrees(yaw))} deg, {cmsg}, gripper {g}')
            if held is not False:
                break
            self.log.warn(f'[pick] {color} missed: {tries[-1]}')
            self._gripper(arm.GRIPPER_OPEN)
            self._move(q_pre, 1.0, check_path=False)
        if held is False:
            self.arm_default()
            return False, (f'pick {color}: missed (gripper reads {g}, >= {arm.GRIPPER_HELD_MAX} = empty) ['
                           + ' | '.join(tries) + ']')
        if len(tries) > 1:
            cmsg += f'; grasped on try {len(tries)}'
        self._move(q_lift if q_lift is not None else q_pre, 1.2)
        self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
        held2, g2 = self._gripper_held()
        if held2 is False:
            self.holding = None
            return False, f'pick {color}: dropped while lifting (gripper reads {g2})'
        self.holding = color
        # one cube per colour in the arena: drop every world-model copy of it (place_on re-adds it)
        self._wm_remove(f'cube_{color}')
        pm = self._apply(Tmb, pb)
        return True, (f'picked {color} at map ({pm[0]:.2f}, {pm[1]:.2f}) [{src}; {cmsg}; {pmsg}; '
                      f'gripper {g if g is not None else "unread"}]')

    def _wm_remove(self, what):
        if not self.wm_remove.service_is_ready():
            return
        req = SetString.Request()
        req.data = what
        self.wm_remove.call_async(req)   # fire and forget

    # ---------------- place_on ----------------
    def _free_spot(self, candidates_base, Tbm, exclude_ids=()):
        """First reachable candidate (base frame) clear of all known items. candidates are sorted."""
        fc, fb = self.p['free_clearance'], self.p['free_clearance_button']
        others = [(self._apply(Tbm, [i['x'], i['y'], i.get('z') or 0.0]),
                   fb if i.get('label') in ('button', 'hole') else fc) for i in self._items()
                  if i.get('id') not in exclude_ids and not str(i.get('label', '')).startswith('pic_')]
        others += [(self._apply(Tbm, [x, y, 0.0]), fb) for xys in self.button_seen.values() for x, y in xys]
        fz, cs = self.p['floor_z'], self.p['cube_size']
        for c in candidates_base:
            if any(np.linalg.norm(o[:2] - c[:2]) < r for o, r in others):
                continue
            p = np.array([c[0], c[1], fz + self.p['place_clearance'] + self.p['grasp_height']])
            if arm.ik_down(p)[0] is None or arm.ik_down(p + [0, 0, self.p['approach']])[0] is None:
                continue
            # ... and the move the place will REALLY make (calibration map + grab offset on top) must plan too.
            # 2026-12-18 11:39: the spot passed the plain check above, the corrected target came out at
            # (0.180, 0.007) = inside the robot's own body box, place_on zone_3 failed 3 times with the blue cube
            # in the hand and no other spot was tried.
            if self._plan_vertical(p + self._level_offset(1), self.p['approach'], q5=0.0)[0] is None:
                continue
            return np.array([c[0], c[1], fz])
        return None

    def _place_on(self, arg, zone):
        target = arg.strip()
        # "hole direct" = experiment: straight from the hand into the opening (no staging beside it)
        self.p['hole_direct'] = target.replace('_', ' ').lower() == 'hole direct'
        if self.p['hole_direct']:
            target = 'hole'
        zone = self._zone(zone)
        self._set_support(zone)
        self._unwedge_left = int(self.p['hole_unwedge_tries'])
        # "hole unwedge blue": a cube is ALREADY wedged in the opening (hand empty): pull it out, then insert it
        mw = re.match(r'hole[ _]unwedge[ _](red|green|blue)$', target.lower())
        if mw:
            Tmb = self.T_map_base()
            if Tmb is None:
                return False, 'no TF map <- base_footprint'
            if not self.on_box_zone:
                return False, 'unwedge: no hole box known here (scan_zone first)'
            ok_u, m_u = self._unwedge(zone, Tmb, mw.group(1))
            self.arm_default()
            return ok_u, m_u
        held, g = self._gripper_held()
        if not self.holding:
            if held:
                self.holding = 'unknown'
            else:
                return False, f'not holding a cube (gripper reads {g}); pick first'
        Tmb = self.T_map_base()
        if Tmb is None:
            return False, 'no TF map <- base_footprint'
        Tbm = np.linalg.inv(Tmb)
        fz, cs = self.p['floor_z'], self.p['cube_size']
        clearance = self.p['place_clearance']
        info = ''
        place_yaw = None       # cube targets: the target's measured yaw (held cube gets turned to it)
        place_level = 1        # level the held cube will sit at
        if target.startswith('cube_'):
            col = target[5:]
            if col not in COLORS:
                return False, f'unknown target {target!r}'
            if col == self.holding:
                return False, f'cannot stack {col} on itself'
            item, pb = self._nearest(self._items(target, zone), Tbm)
            if item is None:
                return False, f'no {target} in the world model ({zone}); scan_zone first'
            above = self._cubes_on_top(item)
            if above:
                return False, (f'{target} already has {", ".join(o["label"] for o in above)} on top; '
                               f'place on the top cube instead')
            level = self._level(item.get('z'))   # 1 = target on the floor, 2 = on one cube, ...
            place_level = level + 1
            stored = np.asarray(pb, float).copy()
            # cubes under the target (same tower): their stored positions are evidence for the tower axis
            below = []
            for it in self._items():
                lab = str(it.get('label', ''))
                if lab.startswith('cube_') and lab != target and it.get('z') is not None and not it.get('in_hole'):
                    q = self._apply(Tbm, [it['x'], it['y'], it['z']])
                    if q[2] < stored[2] - 0.01 and np.linalg.norm(q[:2] - stored[:2]) < 0.04:
                        below.append(q[:2])
            c, info = self._closeup(pb, col, level)
            if c is not None:
                pb = np.asarray(c['p'], float).copy()
                if level >= 2 and self.p['tower_axis_fusion']:
                    # the close-up of a tower top read 1-3 cm off on hardware (2026-12-05) while the cubes
                    # under it were placed well: average the close-up with the stored top + cubes below
                    pts = [pb[:2], stored[:2]] + below
                    fused = np.mean(pts, axis=0)
                    info += (f'; tower axis from {len(pts)} estimates (close-up moved '
                             f'{np.linalg.norm(fused - pb[:2]) * 100:.1f} cm)')
                    pb[:2] = fused
                # turn the held cube to the target's rotation (pick gripped it square to its faces,
                # so held-cube yaw == gripper yaw mod 90 deg). Real robot: q5=0 left it twisted on top.
                place_yaw = c.get('yaw')
                if place_yaw is not None:
                    info += f'; aligned to {target} yaw {math.degrees(place_yaw):.0f} deg'
            elif self.p['require_closeup']:
                self.arm_default()
                return False, f'{target} not confirmed: {info}'
            support_top = fz + level * cs          # top face of the target (tower height from the level)
            spot = np.array([pb[0], pb[1], support_top])
            info += f'; target level {level}, top z {support_top:.3f}'
        elif target == 'hole' and self.p['hole_precise'] and not self.dry_run and self.table_height > 0.02:
            return self._place_in_hole(zone, Tmb)
        elif target == 'hole':
            item, pb = self._nearest(self._items('hole', zone), Tbm)
            if item is None:
                return False, f'no hole in the world model ({zone}); scan_zone first'
            hz = float(np.clip(pb[2] if item.get('z') is not None else fz, fz, fz + 0.15))
            spot = np.array([pb[0], pb[1], hz])
            clearance = self.p['hole_drop']
        elif target.startswith('next_to:'):
            # "next to the horse" = anywhere on the desk of the zone that has the horse picture (user, 2026-12-05)
            name = target.split(':', 1)[1].strip().lower()
            pics = [i for i in self._items() if str(i.get('label', '')).lower() in (f'pic_{name}', name)]
            if not pics:
                pics = [i for i in self._items() if name and name in str(i.get('label', '')).lower()
                        and str(i.get('label', '')).startswith('pic_')]
            item, pb = self._nearest(pics, Tbm)
            if item is None:
                return False, f'no picture {name!r} in the world model; scan zones first'
            pzone = item.get('zone')
            if zone and pzone and pzone != zone:
                return False, f'the {name} picture is in {pzone}, the robot is at {zone}; goto {pzone} first'
            spot = self._free_spot(self._zone_spots(), Tbm)
            if spot is None:
                return False, f'no free reachable spot on the {name} desk'
            info += f'{pzone or zone} desk ({name})'
        elif target.startswith('zone_'):
            if zone and zone != target:
                return False, f'robot is at {zone}, not {target}; goto {target} first'
            spot = self._free_spot(self._zone_spots(), Tbm)
            if spot is None:
                return False, f'no free reachable spot in {target}'
        else:
            return False, f'unknown target {target!r} (cube_<c>|hole|next_to:<picture>|zone_N)'

        # level the placed cube ends up at -> that level's correction (pick used its own level's)
        p_rel = spot + [0, 0, clearance + self.p['grasp_height']] + self._level_offset(place_level)
        plan, pmsg = self._plan_vertical(p_rel, self.p['approach'], yaw=place_yaw,
                                         q5=None if place_yaw is not None else 0.0)
        if plan is None:
            self.arm_default()
            return False, f'place_on {target}: {pmsg}'
        q_pre, q_rel = plan
        q_up, _ = arm.ik_down(p_rel + [0, 0, self.p['approach'] + 0.02], q5=q_rel[4])
        self._move(q_pre, 1.2)
        self._move(q_rel, 1.5, check_path=False)
        self._gripper(self.p['release_pulse'], 0.8)
        self._sleep(0.3)
        self._move(q_up if q_up is not None else q_pre, 1.2, check_path=q_up is None)
        placed = self.holding
        self.holding = None
        pm = self._apply(Tmb, spot)
        # did the stack hold? Look at it from close by: the cube must be seen on the target's axis.
        # If not, report failure WITHOUT a world-model entry: mission_manager then scans, picks it up
        # again and retries (user, 12-08: a stack that fell must not count as done).
        if (target.startswith('cube_') and placed in COLORS and self.p['verify_stack'] and not self.dry_run):
            p_chk = np.array([spot[0], spot[1], spot[2] + cs / 2])
            det, vm = self._closeup(p_chk, placed, place_level)
            off = None if det is None else float(np.linalg.norm(det['p'][:2] - spot[:2]))
            blob = None
            if det is None:
                # YOLO often sees NOTHING this close to a stack (hardware 12-08: a good stack was called
                # failed). Second cue: the cube's colour blob where its top face should be.
                pc, bw = self._cv_top_center(p_chk, placed, place_level)
                blob = None if pc is None else float(np.linalg.norm(pc - spot[:2]))
                vm += f'; colour blob: {bw if pc is None else f"{blob * 1000:.0f} mm off axis"}'
            # third cue: the colour where the new top face should be. The placed colour = it is there; the
            # colour of the cube BELOW showing there = nothing is on it (hardware 12-10: red fell off blue,
            # the close-up saw blue 16 times and no red, and the check still said "assume it holds")
            tc = self._top_colours(spot[:2], spot[2] + cs, place_yaw)
            below = target[5:]
            self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
            if tc is not None:
                vm += f'; colour at the top: ' + ', '.join(f'{k} {v:.0%}' for k, v in tc.items() if v > 0.05)
            # 2026-12-10: a GOOD stack measured 2.4 cm off (limit 2.2) and was re-done, toppling it; the same run's
            # real miss measured 3.6 cm. Positions of a level-2 cube are only good to ~2.5 cm, so the colour at the
            # top decides first: the placed colour where its top face should be = it is on top.
            if tc is not None and tc.get(placed, 0.0) >= 0.3 and tc.get(placed, 0.0) > tc.get(below, 0.0):
                off = min(off, self.p['verify_xy']) if off is not None else 0.0
                vm += ' -> on top by colour'
            # FAIL only on positive evidence that the cube is somewhere else. "Saw nothing" is not evidence.
            if off is not None and off > self.p['verify_xy'] and (blob is None or blob > self.p['verify_xy']):
                return False, (f'stack NOT verified: {placed} is not on {target} '
                               f'({placed} seen {off * 100:.1f} cm from the {target[5:]} cube)')
            if (off is None or off > self.p['verify_xy']) and tc is not None and below in tc \
                    and tc[below] >= 0.45 and tc.get(placed, 0.0) < 0.15:
                return False, (f'stack NOT verified: {placed} is not on {target} (the top of the {below} cube is '
                               f'uncovered: {vm})')
            if off is None and tc is not None and tc.get(placed, 0.0) >= 0.45:
                off = 0.0
                vm += ' -> on top by colour'
            if off is not None and off <= self.p['verify_xy']:
                info = (info + '; ' if info else '') + f'verified on top ({off * 1000:.0f} mm off axis)'
            elif blob is not None and blob <= 1.5 * self.p['verify_xy']:
                info = (info + '; ' if info else '') + f'verified on top by colour ({blob * 1000:.0f} mm off axis)'
            else:
                self.log.warn(f'[place_on] stack check inconclusive ({vm}): assuming it holds')
                info = (info + '; ' if info else '') + f'stack check inconclusive ({vm})'
        else:
            self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
        if placed in COLORS:
            z_c = spot[2] + cs / 2 if target != 'hole' else spot[2]   # resting centre (after the drop)
            # in_hole: the world model / planner must treat it as gone (not pickable again)
            self._publish([{'label': f'cube_{placed}', 'zone': zone, 'x': round(float(pm[0]), 4),
                            'y': round(float(pm[1]), 4), 'z': round(float(self._apply(Tmb, [spot[0], spot[1], z_c])[2]), 4),
                            'conf': 0.6, 'source': 'place', 'in_hole': target == 'hole',
                            'on_box': bool(self.on_box_zone) and target != 'hole'}])
        return True, f'placed {placed} on {target} at map ({pm[0]:.2f}, {pm[1]:.2f}) [{info or pmsg}]'

    # ---------------- press_button ----------------
    def _press_button(self, arg, zone):
        zone = self._zone(zone)
        self._set_support(zone)
        held, g = self._gripper_held()
        if self.holding or held:
            return False, f'holding {self.holding or "something"}; place it before pressing the button'
        Tmb = self.T_map_base()
        if Tmb is None:
            return False, 'no TF map <- base_footprint'
        Tbm = np.linalg.inv(Tmb)
        item, pb = self._nearest(self._items('button', zone), Tbm)
        if item is None:
            return False, f'no button in the world model ({zone}); scan_zone first'
        fz = self.p['floor_z']
        info = 'world model'
        best_det = None
        if self.p['button_refine']:
            q = arm.closeup_pose(np.array([pb[0], pb[1], fz]))
            if q is not None:
                self._move(q, 1.0)
                self._sleep(self.p['settle'])
                dets, m = self._call_vlm(zone)
                best = None
                q_now = self.io.joints()
                top_known = fz + self.p['button_height'] if self.p['button_height'] > 0 else None
                for d in dets or []:
                    if d.get('label') != 'button':
                        continue
                    b = None
                    box = d.get('box_2d')
                    if top_known is not None and box is not None and q_now is not None:
                        # box centre ray onto the button's top plane: the depth-based xy hits the button's
                        # front face (2-6 cm toward the robot on hardware) and is invalid this close anyway
                        y0, x0, y1, x1 = [float(v) / 1000.0 for v in box]
                        ray = np.linalg.inv(arm.CAM_K) @ np.array([(x0 + x1) / 2 * arm.CAM_W, (y0 + y1) / 2 * arm.CAM_H, 1.0])
                        hit = arm.ray_floor_hit(arm.fk(q_now, 'cam'), ray, top_known)
                        if hit is not None:
                            b = np.array([hit[0], hit[1], top_known])
                    if b is None and d.get('x') is not None:
                        b = self._apply(Tbm, [d['x'], d['y'], d.get('z') if d.get('z') is not None else pb[2]])
                    if b is not None:
                        dist = np.linalg.norm(b[:2] - pb[:2])
                        if dist < 0.12 and (best is None or dist < best[0]):
                            best = (dist, b)
                            best_det = d
                if best is not None:
                    info = f'refined {best[0] * 100:.1f} cm by close-up VLM'
                    pb = best[1]
                else:
                    info = f'close-up VLM did not confirm ({m}); using world model'
        top = (pb[2] + self.p['button_top_bias']) if item.get('z') is not None else fz + self.p['button_default_h']
        # better: measure the button top in the depth image (highest surface inside its box). The VLM's
        # box-median z was 9 mm low in one sim run and 9 mm high in another, so a fixed bias can't work.
        zt = self._depth_box_top(best_det) if best_det is not None else None
        if zt is not None and fz + 0.005 < zt < fz + 0.10:
            top = zt
            info += f'; top {zt * 1000:.0f} mm from depth'
        if self.p['button_height'] > 0:
            top = fz + float(self.p['button_height'])
            info += f'; top {self.p["button_height"] * 1000:.0f} mm (measured)'
        top = float(np.clip(top, fz + 0.005, fz + 0.10))
        p_press = np.array([pb[0], pb[1], max(fz + 0.004, top - self.p['press_depth'])])
        plan, pmsg = self._plan_vertical(p_press, (top - p_press[2]) + 0.05, q5=0.0)
        if plan is None:
            self.arm_default()
            return False, f'press_button: {pmsg}'
        q_pre, q_press = plan
        self._gripper(arm.GRIPPER_CLOSE, 0.8)
        self._move(q_pre, 1.2)
        # the down stroke is a STRIKE (user 12-18: the button needs momentum): ~8 cm in press_time s, was 1.5 s
        self.check_abort()                  # sent straight to the servos: _move would stretch it to its 250 pulses/s limit
        self.io.move_q(q_press, float(self.p['press_time']))
        self._sleep(1.0)                    # hold the push so the click registers
        self._move(q_pre, 1.0, check_path=False)
        self._gripper(500, 0.6)
        self._move(arm.pulses_to_q(DEFAULT_PULSES), 1.5)
        pm = self._apply(Tmb, pb)
        return True, f'pressed button at map ({pm[0]:.2f}, {pm[1]:.2f}), top z {top:.3f} [{info}; {pmsg}]'

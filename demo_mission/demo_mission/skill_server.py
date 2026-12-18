#!/usr/bin/env python3
"""Skill server: every robot skill the planner can call is a service here.

All skills use interfaces/srv/SetString (request: data, response: success + message):
    /skill/goto          data = "zone_1" | "zone_2" | "zone_3" | "home"
    /skill/scan_zone     data = "" (current zone)                  -> skills_impl.Manipulation
    /skill/pick          data = "red" | "green" | "blue"
    /skill/place_on      data = "cube_red" | "hole" | "next_to:horse" | "zone_2"
    /skill/press_button  data = ""
    /skill/arm_default   data = ""   (servos 1-5 -> default pose, collision-checked; for tests/recovery)
    /skill/stop          std_srvs/Trigger: abort whatever skill is running (see below)

Only one skill runs at a time (a second call waits up to skill_wait_s for the first to finish, else
"busy"). /skill/stop is served while a skill runs (MultiThreadedExecutor, reentrant group): it sets the
shared abort flag (checked in the Nav2 wait, creep/fine-dock loops, arm waits and before every
Manipulation step), cancels the active Nav2 goal and publishes zero /controller/cmd_vel. It never moves
the arm: an arm move already sent to the servos finishes, the following ones are not sent.

Arm state (self.arm_state, all moves go through /servo_controller so TF follows the commanded joints):
    None      startup / unknown-but-untouched (vendor init pose expected)
    'nav'     drive pose (camera backward)        set by arm_to
    'default' zone pose = vendor startup pose      set by arm_to, or after a manipulation skill that
                                                   ended with the commanded joints at DEFAULT_PULSES
    'manip'   somewhere else (manipulation skill failed/aborted mid-way): goto first returns the arm to
              default via Manipulation.arm_default (collision-checked path), never straight to 'nav'.
A manipulation skill starting in 'nav' first moves the arm to default with arm_to (the same nav<->default
swing goto uses).

goto is two-stage, because zone poses are ~0-4 cm from the zone items and Nav2's wall buffer
(inflation) would never let the robot get there:
    1. Nav2 drives to a STAGING pose: the closest pose with the zone's yaw whose footprint is
       >= stage_clearance from obstacles on the static map.
    2. DOCK: skill_server creeps in a straight line to the zone pose (AMCL, ~cm accuracy),
       publishing /controller/cmd_vel itself, checking the lidar against footprint + final_margin.
    3. FINE DOCK: scan-match the live lidar to the reference scan saved by zone_recorder
       (config/zone_scans/<zone>.npy) and nudge (move-stop-measure) until within ~5 mm of the
       physical spot where the zone was recorded. Independent of AMCL/map error.
The next goto first UNDOCKS (creeps back to the current zone's staging pose), so Nav2 never
starts inside its own buffer.

Try it:
    ros2 service call /skill/goto interfaces/srv/SetString "{data: zone_1}"
"""
import json
import math
import os
import threading
import time

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Point32, Polygon, PoseStamped, PoseWithCovarianceStamped, Twist
from interfaces.srv import SetString
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import Path as NavPath
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener

from servo_controller_msgs.msg import ServoPosition, ServosPosition
from std_srvs.srv import Trigger

from demo_mission import arm
from demo_mission.common import LATCHED, find_opening, icp_2d, scan_to_points, small_obstacles, voxel_downsample
from demo_mission.skills_impl import DEFAULT_PULSES, Manipulation

ARM_POSES_FILE = os.path.expanduser('~/ros2_ws/src/demo_mission/config/arm_poses.yaml')
# vendor startup pose 500/765/15/220/500; ONE definition shared with skills_impl
DEFAULT_ARM_POSE = {f'id{i + 1}': int(v) for i, v in enumerate(DEFAULT_PULSES)}

DEFAULT_ZONES_FILE = os.path.expanduser('~/ros2_ws/src/demo_mission/config/arena_zones.yaml')
SCANS_DIR = os.path.join(os.path.dirname(DEFAULT_ZONES_FILE), 'zone_scans')


def wait_future(future, timeout):
    """Wait for a future from inside a callback (we run a MultiThreadedExecutor)."""
    ev = threading.Event()
    future.add_done_callback(lambda _: ev.set())
    return ev.wait(timeout)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def rect_clearance(px, py, hl, hw):
    """Distance from points (robot frame) to an axis-aligned rectangle; negative inside."""
    ex = np.abs(px) - hl
    ey = np.abs(py) - hw
    outside = np.hypot(np.maximum(ex, 0), np.maximum(ey, 0))
    inside = np.minimum(np.maximum(ex, ey), 0)
    return outside + inside


class SkillServer(Node):
    def __init__(self):
        super().__init__('skill_server')
        p = self.declare_parameter
        p('zones_file', DEFAULT_ZONES_FILE)
        p('scans_dir', SCANS_DIR)              # zone_recorder reference scans <zone>.npy (fine dock)
        p('arm_poses_file', ARM_POSES_FILE)    # named arm poses ('nav', ...)
        p('nav_timeout', 120.0)
        self.hl = p('footprint_half_length', 0.16).value    # measured 32 x 25 cm
        self.hw = p('footprint_half_width', 0.125).value
        self.stage_clearance = p('stage_clearance', 0.10).value  # m, body-to-obstacle for Nav2 goal
        # m, lidar buffer while docking. NOTE: lidar range_min 0.15 m -> blind < ~7.5 cm in front of
        # the body and < ~2.5 cm at the sides, so this only catches obstacles further out.
        self.final_margin = p('final_margin', 0.01).value
        self.dock_tol = p('dock_xy_tolerance', 0.01).value  # approaching from behind, so this is how early it stops
        self.dock_yaw_tol = p('dock_yaw_tolerance', 0.10).value
        self.dock_speed = p('dock_speed', 0.15).value
        self.dock_slow_speed = p('dock_slow_speed', 0.08).value  # within 10 cm
        self.dock_min_speed = p('dock_min_speed', 0.05).value    # below this the motors may stall
        self.dock_timeout = p('dock_timeout', 20.0).value
        self.fine_tol = p('fine_xy_tolerance', 0.005).value      # m
        self.fine_yaw_tol = p('fine_yaw_tolerance', 0.01).value  # rad (~0.6 deg)
        self.fine_max_offset = p('fine_max_offset', 0.20).value  # refuse if scan match says further
        self.fine_iters = p('fine_max_iterations', 15).value
        # after a good fine dock the robot IS at the recorded zone pose (scan match vs the walls, mm):
        # tell AMCL, which can be off by 10-20 deg here (real robot 2026-12-04: AMCL 17 deg off while
        # the lidar showed the robot square to the wall; the lidar passes under the 16.5 cm desks)
        self.reanchor_amcl = p('reanchor_amcl', True).value
        self.initpose_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
        # carrying a cube: in the 'nav' arm pose the gripper is 4 cm behind the chassis and the cube adds
        # ~1.5 cm (12-08: clipped a wall). Nav2 costmaps take a new footprint on <costmap>/footprint, so the
        # tail is only there while a cube is held (no extra buffer on empty runs).
        self.carry_tail = p('carry_tail', [-0.235, 0.045]).value   # [rear x, half width] in m; [] = off
        self.plan_half_width = float(p('plan_half_width', 0.125).value)   # m, half width of the footprint the route planner uses (0.125 = the real one: OFF. 0.16 was tried 12-17 on a wrong reading of the scene; with a centred obstacle it can close BOTH sides)
        self.fp_pubs = [self.create_publisher(Polygon, f'/{c}/footprint', 1)
                        for c in ('local_costmap', 'global_costmap')]
        # AMCL can be a few cm off and the lidar is blind < 7.5 cm in front: the coarse dock stops
        # this far short of the AMCL target and the scan-matched fine dock does the rest.
        self.coarse_standoff = p('coarse_standoff', 0.04).value
        # Desk with the hole box (user 2026-12-12, kept SIMPLE): LIDAR -> parallel to the desk front + gap to it;
        # CAMERA level at the wall (servo 4 at 344, camera 41 cm high) -> how far the robot really moved on the
        # last centimetres, where the desk is inside the lidar's blind range. Stop box_gap before the desk.
        self.hole_dock_on = bool(p('hole_dock', True).value)
        self.box_gap = float(p('box_gap', 0.02).value)           # m, body front -> desk front (user: 1-2 cm)
        self.wall_pulses = [int(v) for v in p('wall_look_pulses', [500, 765, 15, 344, 500]).value]
        self.wall_clearance = float(p('wall_clearance', 0.005).value)   # m further from the wall than recorded (user 12-12)
        # fine dock failed (no recorded layout matches; record both: zone_recorder 1/2/3 and 1r/2r/3r)
        # then: something straight ahead nearer than desk_split = a desk it can't see under -> dock_gap from it
        self.dock_gap = p('dock_gap', 0.02).value            # wanted robot front -> desk front
        self.zone_layout = {}      # zone -> 'normal' | 'box' (desk rotated, hole box on it), from the last fine dock
        self.lidar_front = p('lidar_front_x', 0.13).value    # front of the lidar housing from the robot centre (m)
        self.lidar_margin = p('lidar_margin', 0.025).value   # never let anything at lidar height get closer than this
        self._lidar_track = None
        self.desk_split = p('desk_split', 0.25).value
        self.desk_probe_hw = p('desk_probe_half_width', 0.08).value
        self.fine_speed = p('fine_speed', 0.04).value          # m/s per pulse (raised if it stalls)
        self.fine_max_step = p('fine_max_step', 0.02).value    # m, never command more per pulse

        cb = ReentrantCallbackGroup()
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose', callback_group=cb)
        self.route_cli = ActionClient(self, ComputePathToPose, 'compute_path_to_pose', callback_group=cb)
        # Nav2 stuck in front of a narrow opening (one obstacle in the doorway leaves ~38 cm per side for a 25 cm
        # robot): measure the opening with the lidar, centre on it, drive straight through, go on with Nav2
        self.squeeze_on = bool(p('squeeze', True).value)
        self.no_progress_s = float(p('no_progress_s', 8.0).value)   # s without 4 cm of movement = Nav2 is stuck
        self.squeeze_speed = float(p('squeeze_speed', 0.10).value)   # m/s (the base moves in jumps below ~0.06)
        self.squeeze_min_width = float(p('squeeze_min_width', 0.29).value)   # m, narrower than this: do not try
        # ... and BEFORE Nav2 gets into it (user 2026-12-17: waiting until it is stuck takes far too long, and when
        # Nav2 did drive through such an opening by itself it hit the obstacle): the route leads through an opening
        # narrower than this, less than squeeze_trigger_dist ahead -> stop Nav2 at once and line up
        self.squeeze_trigger_width = float(p('squeeze_trigger_width', 0.50).value)
        self.squeeze_trigger_dist = float(p('squeeze_trigger_dist', 0.50).value)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.map = None
        self.scan = None
        self.scan_time = 0.0
        self.lidar_tf = None  # (x, y, yaw) of lidar in base_footprint
        self.docked_at = None  # zone name we are currently docked in
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, LATCHED, callback_group=cb)
        # OBSTACLE MEMORY (user 2026-12-17). There is one obstacle (16.5 x 8 cm, tall), it does not move once placed,
        # and the lidar only sees the front 210 deg: driving sideways / backwards past it, or after Nav2 has cleared
        # its costmaps, the robot had forgotten it and hit it. Small free-standing things the lidar sees and the
        # saved map does not explain are collected; the best-supported one is REMEMBERED and published as points
        # (/obstacle_memory/points, map frame) that both costmaps mark for ever. Forgotten only when the lidar
        # looks straight through the spot several times (it was taken away).
        self.obst_on = bool(p('obstacle_memory', True).value)
        # camera -> item distance as the fallback for a far stop (see reach_nudge)
        self.reach_nudge_on = bool(p('reach_nudge', True).value)
        self.reach_want = float(p('reach_want', 0.29).value)    # m ahead of the robot centre: where the item should be
        self.reach_far = float(p('reach_far', 0.33).value)      # no laser line-up here: move when it is further than this
        self.reach_max = float(p('reach_max', 0.37).value)      # laser line-up done: move only when the arm cannot reach
        self.reach_step = float(p('reach_step', 0.12).value)    # m, the most it moves
        self.dock_exact = {}                                    # zone -> the laser line-up ran and succeeded at the last goto
        p('loc_check', True)             # before every goto: the lidar must fit the map at the AMCL pose (else: home scan, else refuse)
        p('loc_min_fit', 0.35)           # share of lidar hits on map walls below which the map position is taken as wrong
        self.obst_cands, self.obst, self.obst_empty = [], None, 0
        self.obst_pub = self.create_publisher(PointCloud2, '/obstacle_memory/points', 2)
        self.create_timer(0.5, self._obstacle_tick, callback_group=cb)
        # LINE-UP + CRAWL switch (param `obstacle_mode`, also live: `ros2 param set /skill_server obstacle_mode false`,
        # panel toggle). true = careful version: line-up spot before the remembered obstacle, squeeze (crawl) through
        # narrow openings, "no progress" recovery. false = fast version: Nav2 drives between the zones by itself.
        # The obstacle MEMORY (remembered obstacle marked in both costmaps) is on in both versions.
        self._squeeze_param, self._obst_param = self.squeeze_on, self.obst_on
        self.set_obstacle_mode(bool(p('obstacle_mode', True).value))
        self.add_on_set_parameters_callback(self._on_params)
        self.plan_pts, self.plan_time = None, 0.0        # Nav2's current route (map frame): where does it go next?
        self.create_subscription(NavPath, '/plan', self._plan_cb, 2, callback_group=cb)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data,
                                 callback_group=cb)
        self.cmd = self.create_publisher(Twist, '/controller/cmd_vel', 1)
        self.arm_pub = self.create_publisher(ServosPosition, '/servo_controller', 1)
        self.drive_pose = p('drive_arm_pose', 'nav').value    # from config/arm_poses.yaml
        self.zone_pose = p('zone_arm_pose', 'default').value  # vendor startup pose
        self.arm_move_s = p('arm_move_s', 2.5).value
        self.arm_state = None  # unknown at start: the first goto always sends the pose
        self.arm_done_at = 0.0
        # quick exploration (user 2026-12-11): 'goto "<zone> view"' stops about view_dist short of the zone pose
        # (no docking) with the camera aimed so the whole desk top AND the picture sheet are in one frame.
        # Arm model: with servo 4 at 290 the camera looks 13 deg below horizontal; desk top in view from 0.37 m
        # ahead of the robot centre (desk front is ~0.48 m ahead at 30 cm back), up to ~0.53 m high at the wall.
        self.view_dist = p('view_dist', 0.30).value
        self.view_rear_ok = bool(p('view_rear', True).value)   # quick look may use the rear-facing driving pose
        self.view_rear = False
        self.view_pulses = [int(v) for v in p('view_arm_pulses', [500, 765, 15, 290, 500]).value]
        self.arm_near_dist = p('arm_switch_distance', 0.6).value  # m before staging: arm -> zone pose
        self.stall_accept = p('stall_accept_dist', 0.10).value  # m: Nav2 stalled this close = arrived
        self.stall_time = p('stall_time', 2.0).value            # s without moving
        self.skill_wait_s = p('skill_wait_s', 10.0).value  # a 2nd skill call waits this long for the 1st

        self.skill_abort = threading.Event()  # /skill/stop; shared with Manipulation (manip.abort)
        self.skill_lock = threading.Lock()    # one skill at a time
        self.running = None                   # name of the running skill
        self.nav_handle = None                # active Nav2 goal handle (for /skill/stop)
        self.at_zone = None                   # zone of the last successful goto (None while driving)
        # manip_dry_run: log servo commands instead of publishing (test/skill_server_dry_run.py, domain 77)
        self.dry_run = p('manip_dry_run', False).value
        # zone items stand on tables: table_height (m above the floor) raises every grasp/place/look plane
        self.table_height = p('table_height', 0.0).value
        # arm reach calibration (radial, m; see skills_impl PARAMS['reach_dr'])
        self.manip = Manipulation(self, dry_run=self.dry_run, table_height=self.table_height,
                                  params={'reach_dr': p('reach_dr', -0.020).value,
                                          'arm_calib_file': p('arm_calib_file', '~/ros2_ws/src/demo_mission/config/arm_calib.yaml').value,
                                          'z_sag_per_m': p('z_sag_per_m', 0.075).value,
                                          'button_height': p('button_height', 0.040).value,
                                          'press_depth': p('press_depth', 0.034).value})   # 12-18: this default was still 0.022 and overrode skills_impl's 0.032
        self.manip.p['hole_precise'] = bool(p('hole_precise', True).value)   # camera-relative hole insertion
        # grab point tuning without editing code: metres forward (+ = away from the robot) and down
        gf, gd = float(p('grasp_fwd', -0.009).value), float(p('grasp_down', 0.015).value)
        for lv in (1, 2, 3):
            self.manip.p[f'grasp_offset_l{lv}'] = [gf, 0.0, -gd]
        self.get_logger().info(f'grab offset: {gf * 1000:+.0f} mm forward, {gd * 1000:.0f} mm down (all levels)')
        # real wrist vs the arm model (scripts/wrist_test.py): direction and zero of servo 5
        from demo_mission import arm as _arm
        _arm.WRIST_SIGN = float(p('wrist_sign', 1.0).value)
        _arm.WRIST_OFFSET = math.radians(float(p('wrist_offset_deg', 0.0).value))
        _arm.J3_OFFSET = math.radians(float(p('j3_offset_deg', 4.6).value))   # elbow zero error (arm.J3_OFFSET); sim: 0
        self.get_logger().info(f'joint 3 zero offset: {math.degrees(_arm.J3_OFFSET):+.1f} deg (compensated in every arm command)')
        # real camera pose on the wrist link (see arm.CAM_FIX_REAL); the simulator passes zeros
        cam_fix = [float(v) for v in p('cam_fix', list(_arm.CAM_FIX_REAL)).value]
        _arm.set_cam_fix(cam_fix)
        self.get_logger().info(f'camera vs URDF: shift {[round(v * 1000) for v in cam_fix[:3]]} mm, pitch {cam_fix[3]:+.1f} deg')
        cal = getattr(self.manip, 'calib_cam_fix', None)
        if self.manip.calib and cal is not None and max(abs(a - b) for a, b in zip(cal, cam_fix)) > 0.002:
            self.get_logger().error(
                f'config/arm_calib.yaml was measured with camera correction {cal} but the camera model now uses '
                f'{cam_fix}: picks WILL be off. Convert it with scripts/recalib_camera.py or redo scripts/arm_calib.py')
        if _arm.WRIST_SIGN != 1.0 or _arm.WRIST_OFFSET:
            self.get_logger().info(f'wrist: sign {_arm.WRIST_SIGN:+.0f}, offset {math.degrees(_arm.WRIST_OFFSET):+.1f} deg')

        skills = {
            'goto': self.goto,
            'scan_zone': lambda a: self.wall_record() if a.strip() == 'wall_record' else (self.glance(a) if a.split()[:1] and a.split()[0] in ('glance', 'glance_wait')
                                    else self._manip(self.manip.scan_zone, a)),
            'pick': lambda a: self._manip(self.manip.pick, a, near='pick'),
            'place_on': lambda a: self._manip(self.manip.place_on, a, near='place_on'),
            'press_button': lambda a: self._manip(self.manip.press_button, a, near='press_button'),
            'arm_default': lambda a: self._manip(self.manip.arm_default, a),
            # 'hover x y' | 'measure' | 'save' | 'clear' | 'off' | 'status'  (scripts/arm_calib.py)
            'arm_calib': lambda a: self._manip(self.manip.arm_calib, a),
        }
        for name, fn in skills.items():
            self.create_service(SetString, f'/skill/{name}',
                                lambda req, res, fn=fn, name=name: self._wrap(name, fn, req, res),
                                callback_group=cb)
        self.create_service(Trigger, '/skill/stop', self._stop_cb, callback_group=cb)
        self.get_logger().info(f'skills ready: {list(skills) + ["stop"]}')

    def _wrap(self, name, fn, req, res):
        self.get_logger().info(f'[{name}] {req.data!r}')
        if not self.skill_lock.acquire(timeout=self.skill_wait_s):
            res.success, res.message = False, f'busy: {self.running} still running (call /skill/stop first)'
            self.get_logger().warn(f'[{name}] -> {res.message}')
            return res
        try:
            self.running = name
            self.skill_abort.clear()   # a stop only aborts skills that were running when it came
            res.success, res.message = fn(req.data.strip())
        except Exception as e:  # never kill the server on a bad call
            self.stop()
            res.success, res.message = False, f'{type(e).__name__}: {e}'
        finally:
            self.running = None
            self.skill_lock.release()
        self.get_logger().info(f'[{name}] -> {res.success} {res.message}')
        return res

    def _stop_cb(self, req, res):
        """Abort the running skill: flag, cancel Nav2, zero velocity. Never moves the arm."""
        self.skill_abort.set()
        h = self.nav_handle
        if h is not None:
            h.cancel_goal_async()
        self.stop()
        res.success = True
        res.message = f'stop sent ({self.running or "nothing"} was running' + \
            (', Nav2 goal cancelled)' if h is not None else ')')
        self.get_logger().warn(f'[stop] {res.message}')
        return res

    def aborted(self):
        return self.skill_abort.is_set()

    def reach_nudge(self, skill, arg):
        """Fallback when the robot stands too far from the desk (user, 2026-12-18): the scan has measured where the
        item is relative to the robot (camera + arm model, 1-2 cm), so drive straight forward until it is
        reach_want ahead. Runs when the laser line-up did not happen at this zone and the item is beyond
        reach_far, or whenever it is beyond reach_max (the arm could not get there at all). One move of at most
        reach_step, lidar-housing guard on, never at the hole-box desk (own approach; the box must not be touched).
        Returns a note for the skill's reply ('' = nothing done)."""
        zone = self.at_zone or self.infer_zone()
        if self.dry_run or not self.reach_nudge_on or not zone or zone == 'home' or self.box_known(zone):
            return ''
        a = (arg or '').strip().lower()
        label = {'pick': 'cube_' + a, 'press_button': 'button'}.get(skill, a if a.startswith('cube_') else None)
        world = getattr(self.manip, 'world', None)
        items = world.get('items', []) if isinstance(world, dict) else []
        it = next((i for i in items if i.get('label') == label and i.get('zone') == zone and i.get('x') is not None), None)
        if it is None:
            return ''
        try:
            p = np.linalg.inv(self.manip.T_map_base()) @ np.array([float(it['x']), float(it['y']), 0.0, 1.0])
        except Exception as e:  # noqa: BLE001
            return f'reach check not possible ({e})'
        fwd = float(p[0])
        exact = self.dock_exact.get(zone, False)
        if abs(p[1]) > 0.25 or fwd > 0.60 or fwd <= (self.reach_max if exact else self.reach_far):
            return ''
        step = min(fwd - self.reach_want, self.reach_step, self.lidar_gap() - self.lidar_margin)
        if step < 0.015:
            return f'{label} is {fwd * 100:.0f} cm ahead, but something at lidar height is in the way: not moving closer'
        x, y, th = self.robot_pose()
        ok, msg = self.creep_to(x + step * math.cos(th), y + step * math.sin(th), th)
        x1, y1, _ = self.robot_pose()
        moved = (x1 - x) * math.cos(th) + (y1 - y) * math.sin(th)
        note = (f'{label} was {fwd * 100:.0f} cm ahead' + ('' if exact else ' (no laser line-up at this desk)')
                + f': moved {moved * 100:.1f} cm closer' + ('' if ok else f' ({msg})'))
        self.get_logger().warn(f'[reach] {note}')
        return note

    def _manip(self, fn, arg, near=None):
        """Run a Manipulation skill at the current zone and keep self.arm_state truthful."""
        self.arm_wait()                    # a goto arm swing may still be running
        if self.aborted():
            return False, 'stopped'
        if near:
            try:
                note = self.reach_nudge(near, arg)
            except Exception as e:  # noqa: BLE001  the fallback must never stop the skill itself
                note = ''
                self.get_logger().warn(f'[reach] {type(e).__name__}: {e}')
            if note:
                ok, msg = self._manip(fn, arg)
                return ok, f'{msg} [{note}]'
        if self.arm_state in ('nav', 'view', 'wall'):   # camera backward / on the picture: back to default first
            ok, msg = self.arm_to('default')
            if not ok:
                return False, msg
        if self.aborted():
            return False, 'stopped'
        self.arm_state = 'manip'           # unknown until the skill says otherwise
        try:
            # skill_server restarted while docked: at_zone is lost -> infer it from the pose
            return fn(arg, zone=self.at_zone or self.infer_zone() or None)
        finally:
            at = self.manip.at_default()
            self.arm_state = 'default' if at else 'manip'
            if not at:
                self.get_logger().warn('[arm] not in default pose after the skill; '
                                       'next goto first runs arm_default')

    # ---------------- sensors ----------------
    def _map_cb(self, m):
        a = np.asarray(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        rows, cols = np.nonzero(a >= 65)
        res = m.info.resolution
        o = m.info.origin.position
        self.map = (o.x + (cols + 0.5) * res, o.y + (rows + 0.5) * res, res)
        self.get_logger().info(f'map: {len(rows)} occupied cells')

    def _scan_cb(self, m):
        self.scan = m
        self.scan_time = time.monotonic()

    def robot_pose(self):
        t = self.tf.lookup_transform('map', 'base_footprint', Time())
        tr = t.transform.translation
        return tr.x, tr.y, yaw_of(t.transform.rotation)

    def scan_points_base(self):
        """Current lidar hits in base_footprint (x, y)."""
        if self.scan is None:
            return None
        if self.lidar_tf is None:
            t = self.tf.lookup_transform('base_footprint', self.scan.header.frame_id, Time())
            self.lidar_tf = (t.transform.translation.x, t.transform.translation.y,
                             yaw_of(t.transform.rotation))
        m = self.scan
        r = np.asarray(m.ranges, dtype=float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > m.range_min) & (r < min(m.range_max, 2.0))
        r, a = r[ok], a[ok]
        lx, ly, lyaw = self.lidar_tf
        x = lx + r * np.cos(a + lyaw)
        y = ly + r * np.sin(a + lyaw)
        return x, y

    def stop(self):
        for _ in range(3):
            self.cmd.publish(Twist())
            time.sleep(0.02)

    # ---------------- staging pose from static map ----------------
    def map_clearance(self, x, y, yaw):
        mx, my, res = self.map
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = mx - x, my - y
        near = (np.abs(dx) < 1.0) & (np.abs(dy) < 1.0)
        dx, dy = dx[near], dy[near]
        if len(dx) == 0:
            return 1.0
        px, py = c * dx + s * dy, -s * dx + c * dy
        return float(np.min(rect_clearance(px, py, self.hl, self.hw))) - res / 2

    def lidar_unstick(self, why=''):
        """No lidar scans: the housing is probably pressed against a desk edge and the lidar has stopped spinning
        (user, 2026-12-11). Back off a few millimetres and wait for it to spin up; up to 3 times.
        True when scans are back."""
        for i in range(3):
            if self.aborted():
                return False
            if self.scan is not None and time.monotonic() - self.scan_time < 1.0:
                return True
            self.get_logger().warn(f'[lidar] no scans{" (" + why + ")" if why else ""}: backing off a little ({i + 1}/3)')
            tw = Twist()
            tw.linear.x = -0.04
            t_end = time.monotonic() + 0.2
            while time.monotonic() < t_end and not self.aborted():
                self.cmd.publish(tw)
                time.sleep(0.05)
            self.stop()
            t_end = time.monotonic() + 4.0           # spin-up
            while time.monotonic() < t_end and not self.aborted():
                if self.scan is not None and time.monotonic() - self.scan_time < 0.5:
                    return True
                time.sleep(0.1)
        return self.scan is not None and time.monotonic() - self.scan_time < 1.0

    def view_pose(self, z):
        """Pose for one picture of the whole zone: about view_dist straight back from the zone pose, the first
        spot there with stage_clearance on the map (else the staging pose)."""
        x0, y0, yaw = float(z['x']), float(z['y']), float(z['yaw'])
        sx, sy, syaw, _ = self.staging_pose(z)
        for d in np.arange(self.view_dist, self.view_dist + 0.31, 0.02):
            x, y = x0 - d * math.cos(yaw), y0 - d * math.sin(yaw)
            if self.map_clearance(x, y, yaw) >= self.stage_clearance:
                return x, y, yaw, float(d)
        return sx, sy, syaw, math.hypot(sx - x0, sy - y0)

    def glance(self, arg):
        """scan_zone "glance <zone>": one picture from where the robot stands, read by Gemini in the BACKGROUND
        (returns at once). scan_zone "glance_wait": wait for all pictures taken so far; message = JSON per zone."""
        parts = arg.split()
        wait = parts[0] == 'glance_wait'
        if not wait:
            self.arm_wait()
            rear = self.view_rear and self.arm_state == self.drive_pose
            if not rear and self.arm_state != 'view':
                ok, msg = self.arm_to('view') if self.arm_state in ('default', 'nav') else (False, f'arm is in {self.arm_state}')
                if not ok:
                    return False, f'glance: camera not aimed ({msg})'
            self.skill_abort.wait(0.5)       # base and arm at rest before the frame is taken
        cli = self.manip.vlm
        if not cli.wait_for_service(timeout_sec=2.0):
            return False, '/vlm/detect not available'
        fut = cli.call_async(SetString.Request(data='glance_wait' if wait else f'{parts[1] if len(parts) > 1 else ""} glance' + (' rot180' if rear else '')))
        t_end = time.time() + (60.0 if wait else 8.0)
        while not fut.done() and time.time() < t_end and not self.aborted():
            time.sleep(0.05)
        if not fut.done() or fut.result() is None:
            return False, 'stopped' if self.aborted() else 'vlm timeout'
        return fut.result().success, fut.result().message

    def staging_pose(self, z):
        """Closest pose (same yaw) whose footprint is >= stage_clearance from map obstacles."""
        x0, y0, yaw = float(z['x']), float(z['y']), float(z['yaw'])
        t_wait = time.time() + 10.0       # right after startup the latched /map may not be in yet
        while self.map is None and time.time() < t_wait and not self.aborted():
            time.sleep(0.1)
        if self.map is None:
            raise RuntimeError('no /map received (is the map server running?)')
        if self.map_clearance(x0, y0, yaw) >= self.stage_clearance:
            return x0, y0, yaw, False
        best = None
        for r in np.arange(0.02, 0.61, 0.02):
            for th in np.linspace(-math.pi, math.pi, 48, endpoint=False):
                x, y = x0 + r * math.cos(th), y0 + r * math.sin(th)
                if self.map_clearance(x, y, yaw) >= self.stage_clearance:
                    best = (x, y)
                    break
            if best:
                break
        if best is None:
            raise RuntimeError('no staging pose within 0.6 m with enough clearance')
        return best[0], best[1], yaw, True

    # ---------------- Nav2 ----------------
    def nav_to(self, x, y, yaw, near_cb=None, near_dist=0.6):
        if not self.nav.wait_for_server(timeout_sec=5.0):
            return False, 'navigate_to_pose action server not available (is navigation running?)'
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z = math.sin(yaw / 2.0)
        ps.pose.orientation.w = math.cos(yaw / 2.0)
        goal.pose = ps
        fired = []
        # Nav2 REJECTS goals while it is still starting up (lifecycle not active yet). 2026-12-12: a mission sent
        # 13 s after the launch had all three quick-look gotos rejected within a second, so every zone got the
        # slow full visit. Keep asking for up to 25 s.
        t_rej = time.time() + 25.0
        while True:
            send = self.nav.send_goal_async(goal)
            if wait_future(send, 10.0) and send.result().accepted:
                break
            if self.aborted():
                return False, 'stopped'
            if time.time() > t_rej:
                return False, 'goal rejected (is Nav2 active? give a pose estimate / wait for it to start)'
            self.get_logger().warn('[goto] Nav2 rejected the goal (still starting?): asking again in 2 s')
            self.skill_abort.wait(2.0)
            goal.pose.header.stamp = self.get_clock().now().to_msg()
        if self.aborted():             # stop arrived while the goal was being sent
            send.result().cancel_goal_async()
            return False, 'stopped'
        handle = send.result()
        self.nav_handle = handle
        try:
            result = handle.get_result_async()
            timeout = self.get_parameter('nav_timeout').value
            t_end = time.time() + timeout
            t_start = time.time()
            hist = []   # (t, x, y) of the robot, for the stall check
            slow = []   # the same over no_progress_s: Nav2 stuck far from the goal (recoveries can go on for minutes)
            t_chk, n_narrow = 0.0, 0
            while not result.done():
                if self.aborted():
                    handle.cancel_goal_async()
                    self.stop()
                    return False, 'stopped'
                if time.time() > t_end:
                    handle.cancel_goal_async()
                    return False, f'nav timeout after {timeout:.0f}s'
                try:
                    rx, ry, _ = self.robot_pose()
                except Exception:
                    rx = None
                if rx is not None:
                    now = time.time()
                    d = math.hypot(x - rx, y - ry)
                    # arm to the zone pose by the robot's real distance to the goal (Nav2's
                    # distance_remaining can be ~0 right after the goal starts)
                    if near_cb is not None and not fired and now - t_start > 1.0 and d < near_dist:
                        fired.append(d)
                        near_cb()
                    # MPPI often stalls a few cm short of the staging pose until the progress
                    # checker aborts (+ a recovery spin): if we're close and haven't moved for
                    # stall_time, accept it; creep_to does the last centimetres anyway.
                    hist.append((now, rx, ry))
                    hist = [h for h in hist if now - h[0] <= self.stall_time]
                    moved = math.hypot(hist[-1][1] - hist[0][1], hist[-1][2] - hist[0][2])
                    if (d < self.stall_accept and now - t_start > self.stall_time
                            and hist[-1][0] - hist[0][0] >= self.stall_time * 0.9 and moved < 0.01):
                        handle.cancel_goal_async()
                        self.stop()
                        return True, f'close enough ({d * 100:.1f} cm, stalled {self.stall_time:.0f}s)'
                    if self.squeeze_on and not self.dry_run and now - t_chk > 0.25:
                        t_chk = now
                        op = self.opening_on_route()
                        n_narrow = n_narrow + 1 if op is not None else 0
                        if n_narrow >= 2:                 # seen in two scans in a row
                            handle.cancel_goal_async()
                            self.stop()
                            return False, (f'narrow opening on the route ({op["width"] * 100:.0f} cm wide, '
                                           f'{op["near"] * 100:.0f} cm ahead)')
                    slow.append((now, rx, ry))
                    slow = [h for h in slow if now - h[0] <= self.no_progress_s]
                    if (d >= self.stall_accept and now - t_start > self.no_progress_s + 2.0
                            and slow[-1][0] - slow[0][0] >= self.no_progress_s * 0.9
                            and max(math.hypot(h[1] - rx, h[2] - ry) for h in slow) < 0.04):
                        handle.cancel_goal_async()
                        self.stop()
                        return False, f'no progress for {self.no_progress_s:.0f} s, {d * 100:.0f} cm from the goal'
                time.sleep(0.05)
        finally:
            self.nav_handle = None
        status = result.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            return True, 'ok'
        if self.aborted():      # /skill/stop cancelled the goal (result may arrive before the flag check)
            return False, 'stopped'
        return False, f'navigation ended with status {status}'

    # ---------------- Nav2 stuck at a narrow opening: centre and drive straight through ----------------
    def set_obstacle_mode(self, on):
        self.obstacle_mode = bool(on)
        self.squeeze_on = self.obstacle_mode and self._squeeze_param
        self.obst_on = self._obst_param        # the obstacle memory stays on in BOTH versions (user, 12-17)
        self.get_logger().warn('[mode] line-up and crawl ' + ('ON: lines up and squeezes through narrow openings'
                                                              if self.obstacle_mode else 'OFF: fast version, Nav2 drives through by itself')
                               + '; the obstacle memory is on in both')

    def _on_params(self, params):
        from rcl_interfaces.msg import SetParametersResult
        for q in params:
            if q.name == 'obstacle_mode':
                self.set_obstacle_mode(bool(q.value))
        return SetParametersResult(successful=True)

    def _obstacle_tick(self):
        if not self.obst_on:
            return
        try:
            self._obstacle_update()
        except Exception as e:  # noqa: BLE001  never let the memory take the skills down
            self.get_logger().warn(f'[obstacle] {type(e).__name__}: {e}', throttle_duration_sec=10.0)
        o = self.obst
        if o is None:
            return
        P = o['pts']
        gx, gy = np.meshgrid(np.arange(P[:, 0].min(), P[:, 0].max() + 0.011, 0.02),
                             np.arange(P[:, 1].min(), P[:, 1].max() + 0.011, 0.02))      # filled, not just its outline
        xy = np.vstack([P, np.c_[gx.ravel(), gy.ravel()]])
        cloud = np.c_[xy, np.full(len(xy), 0.20)].astype(np.float32)
        msg = PointCloud2()
        msg.header = Header(stamp=self.get_clock().now().to_msg(), frame_id='map')
        msg.height, msg.width = 1, len(cloud)
        msg.fields = [PointField(name=n_, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n_ in enumerate('xyz')]
        msg.is_bigendian, msg.point_step, msg.row_step, msg.is_dense = False, 12, 12 * len(cloud), True
        msg.data = cloud.tobytes()
        self.obst_pub.publish(msg)

    def _obstacle_update(self):
        if self.map is None or self.scan is None or time.monotonic() - self.scan_time > 0.5 or self.dry_run:
            return
        sp = self.scan_points_base()
        # 2026-12-18 00:14: things "remembered" while the robot's map position was wrong (before it was set) and the
        # user's feet at the start spot (108 sightings) held the memory; the real obstacle only got in 3 minutes
        # later, after the exploration had driven past it twice. Now: nothing is learnt while the lidar does not
        # fit the map, and what was learnt is dropped when the position turns out to be wrong.
        fit = self.map_fit()
        if fit is not None and fit < 0.4:
            return          # no clearing: while the robot turns the fit drops to 16-24 % for a moment (run 00:47,
            #                 the memory was wiped twice mid-drive); a wrong map position simply teaches nothing
        rx, ry, ryaw = self.robot_pose()
        c, s_ = math.cos(ryaw), math.sin(ryaw)
        keep = np.hypot(sp[0], sp[1]) < 1.8
        P = np.c_[rx + c * sp[0][keep] - s_ * sp[1][keep], ry + s_ * sp[0][keep] + c * sp[1][keep]]
        now = time.monotonic()
        if not hasattr(self, '_desks') or now - self._desks[0] > 20.0:
            desks = []
            for zn, z in self.load_zones().items():          # the desks themselves are not "the obstacle"
                for v in (z, z.get('alt') if isinstance(z.get('alt'), dict) and 'x' in z.get('alt', {}) else None):
                    if zn != 'home' and v:
                        desks.append((float(v['x']) + 0.33 * math.cos(float(v['yaw'])), float(v['y']) + 0.33 * math.sin(float(v['yaw']))))
            self._desks = (now, desks)
        walls = np.c_[self.map[0], self.map[1]]
        near_w = walls[np.hypot(walls[:, 0] - rx, walls[:, 1] - ry) < 2.2]
        for cl in small_obstacles(P, near_w):
            cen = np.median(cl, axis=0)
            if any(math.hypot(cen[0] - dx, cen[1] - dy) < 0.40 for dx, dy in self._desks[1]):
                continue
            hit = next((o for o in self.obst_cands if math.hypot(o['c'][0] - cen[0], o['c'][1] - cen[1]) < 0.15), None)
            if hit is None:
                self.obst_cands.append({'c': cen, 'pts': cl, 'hits': 1, 'last': now, 'empty': 0})
                continue
            allp = np.vstack([hit['pts'], cl])
            allp = allp[np.unique(np.round(allp / 0.02).astype(int), axis=0, return_index=True)[1]]
            cen2 = np.median(allp, axis=0)
            # no fatter than the obstacle can be (16.5 x 8 cm: 9.2 cm from its middle to a corner). 19:40: a blob
            # 26 cm across closed the 29 cm opening beside it in the route planner's map
            hit['pts'] = allp[np.hypot(allp[:, 0] - cen2[0], allp[:, 1] - cen2[1]) < 0.095]
            hit['c'], hit['hits'], hit['last'] = cen2, hit['hits'] + 1, now
        # gone again? the lidar looks straight THROUGH the spot (front 190 deg, 0.25-1.5 m away). Checked for EVERY
        # candidate, not only the remembered one: a foot that stood somewhere for a few seconds must not outvote
        # the real obstacle for the rest of the day.
        ang, rng = np.arctan2(sp[1], sp[0]), np.hypot(sp[0], sp[1])
        for o in list(self.obst_cands):
            dx, dy = o['c'][0] - rx, o['c'][1] - ry
            bx, by = c * dx + s_ * dy, -s_ * dx + c * dy
            r = math.hypot(bx, by)
            if not (0.25 < r < 1.5 and abs(math.degrees(math.atan2(by, bx))) < 95):
                continue
            a0 = math.atan2(by, bx)
            beam = np.abs(np.arctan2(np.sin(ang - a0), np.cos(ang - a0))) < math.atan2(0.04, r)
            if beam.sum() >= 3 and np.all(rng[beam] > r + 0.20):
                o['empty'] = o.get('empty', 0) + 1
            elif np.any(np.abs(rng[beam] - r) < 0.15):
                o['empty'] = 0
            if o.get('empty', 0) >= 8:
                if o is self.obst:
                    self.get_logger().warn(f'[obstacle] the spot at ({o["c"][0]:.2f}, {o["c"][1]:.2f}) is empty now: forgotten')
                    self.obst = None
                self.obst_cands = [q for q in self.obst_cands if q is not o]
        self.obst_cands = [o for o in self.obst_cands if o['hits'] >= 6 or now - o['last'] < 30.0]
        best = max(self.obst_cands, key=lambda o: o['hits'], default=None)
        # the remembered one is replaced only by a clearly better supported one (no flipping between two)
        if best is not None and best['hits'] >= 6 and best is not self.obst \
                and (self.obst is None or best['hits'] >= 2 * self.obst['hits']):
            self.obst = best
            ext = math.hypot(np.ptp(best['pts'][:, 0]), np.ptp(best['pts'][:, 1]))
            self.get_logger().warn(f'[obstacle] REMEMBERED at map ({best["c"][0]:.2f}, {best["c"][1]:.2f}), '
                                   f'{ext * 100:.0f} cm across, seen {best["hits"]} times: kept in the costmaps from now on')

    def _plan_cb(self, m):
        if m.poses:
            self.plan_pts = np.array([[p_.pose.position.x, p_.pose.position.y] for p_ in m.poses])
            self.plan_time = time.monotonic()

    def opening_on_route(self):
        """Is the route about to lead THROUGH a narrow opening? Looks at the lidar in the direction the route takes
        over the next 40 cm. Returns find_opening's dict when: both edges are seen, the opening is narrower than
        squeeze_trigger_width, its nearer edge is within squeeze_trigger_dist, the route runs between the two edges
        (not beside a desk that merely stands ahead) and goes on well past them (not a goal just before a desk)."""
        P = self.plan_pts
        sp = self.scan_points_base()
        if P is None or len(P) < 5 or time.monotonic() - self.plan_time > 4.0 or sp is None \
                or time.monotonic() - self.scan_time > 0.6:
            return None
        try:
            rx, ry, ryaw = self.robot_pose()
        except Exception:  # noqa: BLE001
            return None
        d = np.hypot(P[:, 0] - rx, P[:, 1] - ry)
        i0 = int(np.argmin(d))
        if d[i0] > 0.30:                                  # the robot is not on this route (old plan)
            return None
        seg = np.hypot(np.diff(P[i0:, 0]), np.diff(P[i0:, 1]))
        along = np.concatenate([[0.0], np.cumsum(seg)])
        left = float(along[-1])                           # route length still to go
        k = i0 + int(np.searchsorted(along, 0.40))
        if k >= len(P) or left < 0.70:
            return None
        phi = math.atan2(P[k, 1] - ry, P[k, 0] - rx)
        a = wrap(ryaw - phi)                              # robot frame -> frame looking along the route
        c, s_ = math.cos(a), math.sin(a)
        # what stands around the route: the lidar's points, the REMEMBERED obstacle and the map's walls (the last
        # two also when the robot drives sideways / backwards and the lidar looks elsewhere)
        bx, by = [sp[0]], [sp[1]]
        cr, sr = math.cos(ryaw), math.sin(ryaw)
        extra = []
        if self.obst is not None:
            extra.append(self.obst['pts'])
        if self.map is not None:
            w = np.c_[self.map[0], self.map[1]]
            extra.append(w[np.hypot(w[:, 0] - rx, w[:, 1] - ry) < 1.1])
        for e in extra:
            ex, ey = e[:, 0] - rx, e[:, 1] - ry
            bx.append(cr * ex + sr * ey)
            by.append(-sr * ex + cr * ey)
        bx, by = np.concatenate(bx), np.concatenate(by)
        pts = np.c_[c * bx - s_ * by, s_ * bx + c * by]
        op = find_opening(pts, self.hl, self.hw, depth=0.70)
        if op is None or math.isinf(op['width']) or op['width'] <= 0.0:
            return None
        if op['width'] >= self.squeeze_trigger_width or not (self.hl + 0.03 < op['near'] < self.squeeze_trigger_dist):
            return None
        if abs(op['y']) > 0.5 * op['width'] - 0.05:       # the route does not run between the two edges
            return None
        far = op['drive'] - self.hl - 0.25                # the far edge, along the route
        if left < far + 0.20:                             # the route ends at / just behind it: a desk, not a doorway
            return None
        return op

    def route_point(self, gx, gy, ahead=0.45):
        """Where the route to (gx, gy) is `ahead` m from the robot (map frame), or the goal itself."""
        try:
            if not self.route_cli.wait_for_server(timeout_sec=1.0):
                return gx, gy
            g = ComputePathToPose.Goal()
            g.goal.header.frame_id = 'map'
            g.goal.header.stamp = self.get_clock().now().to_msg()
            g.goal.pose.position.x, g.goal.pose.position.y = float(gx), float(gy)
            g.goal.pose.orientation.w = 1.0
            g.use_start = False
            send = self.route_cli.send_goal_async(g)
            if not wait_future(send, 3.0) or not send.result().accepted:
                return gx, gy
            res = send.result().get_result_async()
            if not wait_future(res, 4.0):
                return gx, gy
            rx, ry, _ = self.robot_pose()
            for ps in res.result().result.path.poses:
                if math.hypot(ps.pose.position.x - rx, ps.pose.position.y - ry) >= ahead:
                    return ps.pose.position.x, ps.pose.position.y
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'[squeeze] no route from the planner ({e}): aiming at the goal')
        return gx, gy

    def _pulse(self, vx=0.0, vy=0.0, wz=0.0, T=0.2):
        tw = Twist()
        tw.linear.x, tw.linear.y, tw.angular.z = float(vx), float(vy), float(wz)
        t_end = time.monotonic() + T
        while time.monotonic() < t_end and not self.aborted():
            self.cmd.publish(tw)
            time.sleep(0.05)
        self.stop()

    def squeeze(self, gx, gy):
        """Nav2 made no progress. If a narrow opening lies on the route just ahead: turn to it, measure it with the
        lidar (common.find_opening), turn square to it, slide to its middle, drive STRAIGHT through at a steady
        speed, stop. Refused when the opening is narrower than squeeze_min_width or something stands right in
        front of the body. (ok, message)"""
        tx, ty = self.route_point(gx, gy)
        px, py, pyaw = self.robot_pose()
        aim = math.atan2(ty - py, tx - px)
        for _ in range(4):                                   # face the way the route goes
            e = wrap(aim - self.robot_pose()[2])
            if abs(e) < math.radians(4) or self.aborted():
                break
            e = max(-0.6, min(0.6, e))
            self._pulse(wz=math.copysign(0.4, e), T=abs(e) / 0.4)
            time.sleep(0.3)
        op, log = None, []
        for it in range(6):
            if self.aborted():
                return False, 'stopped'
            pts = self.fresh_points()
            if pts is None:
                return False, 'no lidar scan'
            op = find_opening(pts, self.hl, self.hw)
            if op is None:
                return False, 'no obstacle ahead: nothing to squeeze through'
            if op['width'] < self.squeeze_min_width:
                return False, f'the opening ahead is only {op["width"] * 100:.0f} cm wide (robot {2 * self.hw * 100:.0f} cm): not trying'
            # ONLY a real squeeze: both edges there, close by, and narrow. 2026-12-17 18:16, second call in one goto:
            # two room walls 49 cm apart far ahead were taken for an opening and a 1 m straight drive began.
            if math.isinf(op['width']) or op['width'] > 0.60 or op['near'] > 0.60:
                return False, (f'no narrow opening right ahead (free stretch {"open" if math.isinf(op["width"]) else str(round(op["width"] * 100)) + " cm"}, '
                               f'{op["near"] * 100:.0f} cm away): not a squeeze case')
            if abs(op['turn']) > math.radians(3):
                self._pulse(wz=math.copysign(0.3, op['turn']), T=abs(op['turn']) / 0.3)
                log.append(f'turned {math.degrees(op["turn"]):+.0f} deg')
            elif abs(op['y']) > 0.012:
                y = max(-0.15, min(0.15, op['y']))
                self._pulse(vy=math.copysign(0.06, y), T=abs(y) / 0.06)
                log.append(f'slid {y * 100:+.1f} cm')
            else:
                break
            time.sleep(0.3)
        wtxt = 'open on one side' if math.isinf(op['width']) else f'{op["width"] * 100:.0f} cm wide'
        # never further than the floor is free straight ahead of the body (10 cm kept), and never more than 80 cm
        ahead = pts[(np.abs(pts[:, 1]) < self.hw + 0.02) & (pts[:, 0] > self.hl)]
        free = float(ahead[:, 0].min()) - self.hl - 0.10 if len(ahead) else 9.0
        dist = min(op['drive'], free, 0.80)
        if dist < 0.15:
            return False, f'only {max(free, 0.0) * 100:.0f} cm of free floor straight ahead: not driving'
        self.get_logger().warn(f'[squeeze] opening {wtxt}, {op["y"] * 100:+.1f} cm off centre ({"; ".join(log) or "already lined up"}): '
                               f'driving {dist * 100:.0f} cm straight through')
        v, t_end = self.squeeze_speed, time.monotonic() + dist / self.squeeze_speed
        while time.monotonic() < t_end:
            if self.aborted():
                self.stop()
                return False, 'stopped'
            sp = self.scan_points_base()
            vy = 0.0
            if sp is not None and time.monotonic() - self.scan_time < 0.6:
                sx, sy = sp
                if np.any((sx > self.hl - 0.02) & (sx < self.hl + 0.07) & (np.abs(sy) < self.hw + 0.005)):
                    self.stop()
                    return False, 'something right in front of the body while driving through: stopped'
                o2 = find_opening(np.c_[sx, sy], self.hl, self.hw)
                if o2 is not None and o2['width'] >= self.squeeze_min_width and abs(o2['y']) < 0.08:
                    vy = max(-0.03, min(0.03, 0.8 * o2['y']))          # keep to the middle while both edges are in view
            tw = Twist()
            tw.linear.x, tw.linear.y = float(v), float(vy)
            self.cmd.publish(tw)
            time.sleep(0.05)
        self.stop()
        return True, f'drove {dist * 100:.0f} cm straight through an opening {wtxt} ({"; ".join(log) or "lined up"})'

    def gate_on_route(self, gx, gy):
        """Does the route to (gx, gy) pass right by the REMEMBERED obstacle (through the opening beside it)?
        Then return the place to line up from: (x, y, yaw) on the route 50 cm before the point where it is nearest
        to the obstacle, facing along the route. None = no obstacle known, no route, or the route keeps clear."""
        o = self.obst
        if o is None or not self.squeeze_on or self.dry_run:
            return None
        try:
            if not self.route_cli.wait_for_server(timeout_sec=1.0):
                return None
            g = ComputePathToPose.Goal()
            g.goal.header.frame_id = 'map'
            g.goal.header.stamp = self.get_clock().now().to_msg()
            g.goal.pose.position.x, g.goal.pose.position.y = float(gx), float(gy)
            g.goal.pose.orientation.w = 1.0
            g.use_start = False
            send = self.route_cli.send_goal_async(g)
            if not wait_future(send, 3.0) or not send.result().accepted:
                return None
            res = send.result().get_result_async()
            if not wait_future(res, 4.0):
                return None
            P = np.array([[q.pose.position.x, q.pose.position.y] for q in res.result().result.path.poses])
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'[gate] no route ({e})')
            return None
        if len(P) < 8:
            return None
        d = np.hypot(P[:, 0] - o['c'][0], P[:, 1] - o['c'][1])
        k = int(np.argmin(d))
        if d[k] > 0.42:                               # the route keeps clear of the obstacle
            return None
        seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
        along = np.concatenate([[0.0], np.cumsum(seg)])
        if along[k] < 0.25:                           # already at / past it
            return None
        i = int(np.searchsorted(along, max(0.0, along[k] - 0.50)))
        j = min(len(P) - 1, int(np.searchsorted(along, along[i] + 0.25)))
        yaw = math.atan2(P[j, 1] - P[i, 1], P[j, 0] - P[i, 0])
        return float(P[i, 0]), float(P[i, 1]), float(yaw)

    def nav_squeeze(self, x, y, yaw, near_cb=None, near_dist=0.6):
        """nav_to; when Nav2 gets stuck on the way, squeeze through the opening ahead and ask Nav2 again (twice at most)."""
        # KNOWN obstacle on the way: do not let Nav2 find out by itself (19:42: it slid along the wall to the
        # point nearest to the goal and stood there). Drive to the spot 50 cm before the opening, line up, go through.
        gate = self.gate_on_route(x, y)
        if gate is not None:
            self.get_logger().warn(f'[goto] the route passes the remembered obstacle: lining up at ({gate[0]:.2f}, {gate[1]:.2f}) first')
            ok_g, m_g = self.nav_to(gate[0], gate[1], gate[2])
            if self.aborted():
                return False, 'stopped'
            ok_s, m_s = self.squeeze(x, y)
            self.get_logger().info(f'[squeeze] {m_s} (line-up spot: {m_g})')
            if self.aborted():
                return False, 'stopped'
        ok, msg = self.nav_to(x, y, yaw, near_cb=near_cb, near_dist=near_dist)
        for _ in range(3):
            if ok or self.aborted() or self.dry_run:
                break
            if not ('no progress' in msg or 'status' in msg or 'timeout' in msg or 'narrow opening' in msg):
                break
            # stuck CLOSE to the goal (18:16: 31 cm from it, just past the obstacle, which the lidar can no longer
            # see beside / behind the robot but which is still in the costmap): finish with the straight-line creep
            # (its own lidar + footprint check), no squeeze
            try:
                rx, ry, _ = self.robot_pose()
                d_goal = math.hypot(x - rx, y - ry)
            except Exception:  # noqa: BLE001
                d_goal = 9.0
            if not self.squeeze_on:                    # fast version: no line-up / crawl, but never stay wedged
                ok_e, m_e = self.escape()
                self.get_logger().warn(f'[escape] {m_e}')
                ok, msg = self.nav_to(x, y, yaw, near_cb=near_cb, near_dist=near_dist)   # not wedged: Nav2 again
                msg = f'{msg} (after: {m_e})'
                continue
            if d_goal < 0.45 and 'narrow opening' not in msg:
                ok_c, m_c = self.creep_to(x, y, yaw)
                self.get_logger().warn(f'[goto] Nav2 stuck {d_goal * 100:.0f} cm from the goal: finished by a straight creep: {m_c}')
                return ok_c, f'{msg}; last {d_goal * 100:.0f} cm by a straight creep: {m_c}'
            self.get_logger().warn(f'[goto] Nav2 is stuck ({msg}): looking for an opening to drive through')
            ok_s, m_s = self.squeeze(x, y)
            self.get_logger().info(f'[squeeze] {m_s}')
            if not ok_s:
                # not an opening: is the body standing ON something of the map (wall end, remembered obstacle)?
                # Then Nav2 can do nothing at all ("Optimizer fail to compute path", every recovery "Collision
                # Ahead"): step clear of it and let Nav2 try again.
                ok_e, m_e = self.escape()
                self.get_logger().warn(f'[escape] {m_e}')
                if not ok_e:
                    return False, f'{msg}; {m_s}; {m_e}'
                m_s = m_e
            ok, msg = self.nav_to(x, y, yaw, near_cb=near_cb, near_dist=near_dist)
            msg = f'{msg} (after: {m_s})'
        return ok, msg

    def escape_move(self, obst_b, margin=0.05, step=0.10):
        """Where to step (dx, dy in the robot frame) to get clear of the obstacle points obst_b (N x 2, robot
        frame) that lie on or within `margin` of the body; None if nothing is that near or no direction is free."""
        hl, hw = float(self.hl), float(self.hw)
        if obst_b is None or len(obst_b) == 0:
            return None

        def gap(P):                                   # distance of each point to the body rectangle (0 = on it)
            return np.hypot(np.maximum(np.abs(P[:, 0]) - hl, 0.0), np.maximum(np.abs(P[:, 1]) - hw, 0.0))
        near = obst_b[gap(obst_b) < margin]
        if len(near) == 0:
            return None
        away = -near.mean(axis=0)
        a0 = math.atan2(away[1], away[0]) if np.hypot(*away) > 1e-3 else math.pi
        local = obst_b[np.hypot(obst_b[:, 0], obst_b[:, 1]) < 0.8]
        best = None
        for da in (0, 20, -20, 40, -40, 60, -60, 80, -80):         # straight away first, then to either side
            a = a0 + math.radians(da)
            v = np.array([math.cos(a), math.sin(a)]) * step
            # the points the body stands on must end up clear of it, and nothing ELSE may come nearer than it is now
            other = local[gap(local) >= margin]
            ok_near = gap(near - v).min() >= margin and gap(near - v / 2).min() >= gap(near).min()
            ok_other = len(other) == 0 or (gap(other - v).min() >= margin and gap(other - v / 2).min() >= margin)
            side = local[(gap(local) < margin)]
            if ok_near and ok_other and gap(side - v).min() >= gap(side).min():
                best = v
                break
        return None if best is None else (float(best[0]), float(best[1]), len(near))

    def escape(self):
        """Nav2 cannot move because the body overlaps a wall or the remembered obstacle on its map (2026-12-18
        11:54: front corner on the end of a dividing wall, with the cube tail out; stuck for 90 s, 8 gotos
        failed). Slide 10 cm straight away from what it stands on, by the saved map + the remembered obstacle +
        the live lidar. (ok, message)."""
        if self.map is None or self.dry_run:
            return False, 'no map: cannot tell what the robot stands on'
        x, y, th = self.robot_pose()
        W = np.c_[self.map[0], self.map[1]]
        W = W[np.hypot(W[:, 0] - x, W[:, 1] - y) < 1.2]
        if self.obst is not None:
            W = np.vstack([W, self.obst['pts']])
        c, s_ = math.cos(th), math.sin(th)
        B = np.c_[c * (W[:, 0] - x) + s_ * (W[:, 1] - y), -s_ * (W[:, 0] - x) + c * (W[:, 1] - y)]
        # map cells are 5 cm: fill them in a little so that a wall is a surface, not a row of dots
        B = np.vstack([B + [dx, dy] for dx in (-0.02, 0.02) for dy in (-0.02, 0.02)])
        sp = self.scan_points_base()
        if sp is not None and len(sp[0]):
            B = np.vstack([B, np.c_[sp[0], sp[1]]])
        mv = self.escape_move(B)
        if mv is None:
            return False, 'the body is not on a wall or on the remembered obstacle (or no free direction): no escape move'
        dx, dy, n = mv
        speed, dist = 0.08, math.hypot(dx, dy)
        tw = Twist()
        tw.linear.x, tw.linear.y = dx / dist * speed, dy / dist * speed
        t_end = time.monotonic() + dist / speed
        while time.monotonic() < t_end and not self.aborted():
            self.cmd.publish(tw)
            time.sleep(0.05)
        self.stop()
        time.sleep(0.5)
        return True, (f'the body stood on {n} map / obstacle points: slid {dist * 100:.0f} cm clear '
                      f'({dx * 100:+.0f} cm forward, {dy * 100:+.0f} cm left)')

    # ---------------- straight-line creep with 1 cm lidar buffer ----------------
    def lidar_gap(self):
        """How far the robot can still drive FORWARD before something at lidar height reaches the lidar housing
        (m; inf if nothing is there). The lidar sits on top at the front and is not covered by the footprint
        check below: it cannot see anything nearer than 15 cm, so a desk edge at its height vanishes from the
        scan ~11 cm before the housing touches it. The last seen distance is therefore carried forward by
        odometry. 2026-12-10: the robot pressed the lidar against a desk until it stopped spinning."""
        try:
            t = self.tf.lookup_transform('odom', 'base_footprint', Time())
            ox, oy, oyaw = t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)
        except Exception:  # noqa: BLE001
            return float('inf')
        pts = self.scan_points_base()
        if pts is not None and time.monotonic() - self.scan_time < 0.6:
            px, py = pts
            m = (np.abs(py) < 0.10) & (px > self.lidar_front) & (px < 0.60)
            if int(m.sum()) >= 2:
                self._lidar_track = (float(np.min(px[m])) - self.lidar_front, ox, oy, oyaw)
                return self._lidar_track[0]
        if self._lidar_track is None:
            return float('inf')
        g, x0, y0, yaw0 = self._lidar_track
        if abs(wrap(oyaw - yaw0)) > 0.4:
            self._lidar_track = None
            return float('inf')
        fwd = (ox - x0) * math.cos(yaw0) + (oy - y0) * math.sin(yaw0)
        if fwd < -0.25:
            self._lidar_track = None
            return float('inf')
        return g - fwd

    def creep_to(self, gx, gy, gyaw):
        t0 = time.time()
        dt_pred = 0.3
        while rclpy.ok():
            if self.aborted():
                self.stop()
                return False, 'stopped'
            if time.time() - t0 > self.dock_timeout:
                self.stop()
                return False, 'dock timeout'
            x, y, yaw = self.robot_pose()
            ex, ey, eyaw = gx - x, gy - y, wrap(gyaw - yaw)
            d = math.hypot(ex, ey)
            if d < self.dock_tol and abs(eyaw) < self.dock_yaw_tol:
                self.stop()
                return True, f'{d * 100:.1f} cm, {math.degrees(eyaw):.0f} deg off'
            # goal error in robot frame
            c, s = math.cos(yaw), math.sin(yaw)
            bx, by = c * ex + s * ey, -s * ex + c * ey
            vmax = self.dock_slow_speed if d < 0.10 else self.dock_speed
            v = 0.0 if d < self.dock_tol else min(vmax, max(self.dock_min_speed, 1.0 * d))
            vx, vy = (bx / d * v, by / d * v) if d > 1e-6 else (0.0, 0.0)
            wz = max(-0.4, min(0.4, 1.5 * eyaw)) if abs(eyaw) >= self.dock_yaw_tol * 0.5 else 0.0
            # the lidar housing itself: never closer than lidar_margin to anything at its height
            if vx > 0.0:
                g = self.lidar_gap()
                if g < self.lidar_margin + vx * 0.15:
                    self.stop()
                    return True, (f'stopped {d * 100:.1f} cm before the target: something at lidar height is '
                                  f'{max(g, 0.0) * 100:.0f} cm from the lidar (desk edge)')
            # lidar check: predicted pose after dt_pred, footprint + final_margin
            pts = self.scan_points_base()
            if pts is not None:
                px, py = pts
                cur = rect_clearance(px, py, self.hl, self.hw)
                body = cur > 0.0  # points inside the footprint are the robot itself
                if body.any():
                    px, py, cur = px[body], py[body], cur[body]
                    th = wz * dt_pred
                    tx, ty = vx * dt_pred, vy * dt_pred
                    # points in the predicted robot frame
                    qx, qy = px - tx, py - ty
                    cq, sq = math.cos(-th), math.sin(-th)
                    qx, qy = cq * qx - sq * qy, sq * qx + cq * qy
                    nxt = rect_clearance(qx, qy, self.hl, self.hw)
                    bad = (nxt < self.final_margin) & (nxt < cur - 1e-3)
                    if bad.any():
                        self.stop()
                        return False, (f'blocked {d * 100:.1f} cm from target '
                                       f'(obstacle {np.min(nxt[bad]) * 100:.1f} cm from body)')
            tw = Twist()
            tw.linear.x, tw.linear.y, tw.angular.z = float(vx), float(vy), float(wz)
            self.cmd.publish(tw)
            time.sleep(0.05)
        self.stop()
        return False, 'shutdown'

    # ---------------- fine dock: scan matching to the recorded reference scan ----------------
    def fresh_points(self, n=2, settle=0.25):
        """Points from n scans that started after the robot stopped (base frame)."""
        t0 = time.monotonic() + settle
        scans, last = [], None
        deadline = t0 + 3.0
        while len(scans) < n and time.monotonic() < deadline:
            time.sleep(0.02)
            m = self.scan
            if m is not None and self.scan_time > t0 and m is not last:
                scans.append(m)
                last = m
        if not scans:
            return None
        if self.lidar_tf is None:
            self.scan_points_base()
        return voxel_downsample(np.vstack([scan_to_points(m, self.lidar_tf) for m in scans]), 0.01)

    def zone_refs(self, zone):
        """Reference scans of a zone: [(layout, points, zone pose)]. 'normal' = <zone>.npy at the zone pose;
        'box' = <zone>_alt.npy at zones[zone]['alt'] (desk rotated 90 deg for the hole box; zone_recorder 1r/2r/3r)."""
        d = os.path.expanduser(self.get_parameter('scans_dir').value)
        z = self.load_zones().get(zone) or {}
        out = []
        for layout, fn, pose in (('normal', f'{zone}.npy', z), ('box', f'{zone}_alt.npy', z.get('alt'))):
            path = os.path.join(d, fn)
            if pose and os.path.exists(path):
                out.append((layout, np.load(path).astype(float), pose))
        return out

    def fine_dock(self, zone, lock_x=False, want_layout=None):
        """lock_x: correct only sideways + yaw (box layout: forward is not observable in the scan).
        want_layout: use this layout's reference (decided before, from the staging pose)."""
        refs = self.zone_refs(zone)
        if not refs:
            return True, 'no reference scan (re-record zone for mm docking)'
        gain, last_d, layout, ref, pose, blocked = 1.0, None, None, None, None, False
        for it in range(int(self.fine_iters)):
            if self.aborted():
                self.stop()
                return False, 'fine dock: stopped'
            cur = self.fresh_points()
            for _ in range(3):                  # the lidar topic stalls now and then under load (seen 12-08, 12-10)
                if cur is not None or self.aborted():
                    break
                self.get_logger().warn('[fine] no fresh lidar scan in 3 s, waiting')
                cur = self.fresh_points(settle=0.0)
            if cur is None and self.lidar_unstick('fine dock'):
                cur = self.fresh_points(settle=0.0)
            if cur is None:
                return False, 'fine dock: no scan'
            if ref is None:
                # first step: the layout whose reference matches best (most inliers among the good matches)
                tried = [(lay, r, ps) + tuple(icp_2d(cur, r)) for lay, r, ps in refs]
                min_frac = 0.3 if lock_x else 0.5       # the box layout shows few points (two side walls)
                good = [t for t in tried if t[6] <= 0.03 and t[7] >= min_frac]
                if not good:
                    stats = ', '.join(f'{t[0]} rmse {t[6] * 100:.1f} cm {t[7]:.0%}' for t in tried)
                    return False, f'fine dock: poor scan match ({stats} inliers)'
                # Which desk layout is this? The inlier share cannot tell: a box-layout scan is a SUBSET of
                # the normal one (both match ~100 %). The back wall can: with the normal desk the lidar sees
                # it under the desk (26-27 points straight ahead in every recorded scan), the rotated desk
                # with the hole box hides it (0 points).
                n_front = int(((np.abs(cur[:, 1]) < 0.12) & (cur[:, 0] - self.hl > 0.18)
                               & (cur[:, 0] - self.hl < 0.50)).sum())
                want = want_layout or ('normal' if n_front >= 8 else 'box')
                # reference = best inlier share (as on 2026-12-08, which docked well); `want` is only logged
                layout, ref, pose, x, y, th, rmse, frac = max(good, key=lambda t: t[7])
                if len(refs) > 1:
                    self.get_logger().info(f'[fine] {zone}: using the "{want}" reference scan ({n_front} lidar points on '
                                           f'the back wall; 0 = box layout OR view blocked; '
                                           + ', '.join(f'{t[0]} {t[7]:.0%}' for t in tried) + ' inliers)')
            else:
                x, y, th, rmse, frac = icp_2d(cur, ref)
            if rmse > 0.03 or frac < (0.3 if lock_x else 0.5):
                return False, f'fine dock: poor scan match (rmse {rmse * 100:.1f} cm, {frac:.0%} inliers)'
            # robot is at (x, y, th) in the zone frame; target is the zone origin
            c, s = math.cos(th), math.sin(th)
            ex, ey = c * -x + s * -y, -s * -x + c * -y
            if lock_x:
                ex = 0.0
            if ex > 0.0:
                g = self.lidar_gap()
                if ex > g - self.lidar_margin:      # the lidar would touch the desk edge: no further forward
                    ex = max(0.0, g - self.lidar_margin)
                    blocked = True
            d, eyaw = math.hypot(ex, ey), -th
            self.get_logger().info(f'[fine] it {it}: {d * 1000:.1f} mm, {math.degrees(eyaw):.2f} deg '
                                   f'(rmse {rmse * 1000:.1f} mm, {frac:.0%})')
            if d > self.fine_max_offset:
                return False, f'fine dock: scan match says {d * 100:.0f} cm away (wrong spot?)'
            if d < self.fine_tol and abs(eyaw) < self.fine_yaw_tol:
                return True, (f'fine {d * 1000:.0f} mm{" sideways" if lock_x else ""}, {math.degrees(eyaw):.1f} deg in {it} steps'
                              + (f' ({layout} layout)' if len(refs) > 1 else '')
                              + (' (stopped before the desk edge: the lidar would touch it)' if blocked else '')
                              + ('' if (lock_x or blocked) else self.reanchor(zone, pose)))
            # stall handling: if the last pulse barely moved us, go faster (same distance, shorter time)
            if last_d is not None and d > 0.9 * last_d:
                gain = min(2.0, gain * 1.4)
            else:
                gain = 1.0
            last_d = d
            # one short pulse covering at most min(error, fine_max_step): never overshoots on purpose
            step = min(d, self.fine_max_step)
            v = self.fine_speed * gain
            T = max(step / v if d >= self.fine_tol else 0.0, abs(eyaw) / 0.3 if abs(eyaw) >= self.fine_yaw_tol else 0.0, 0.05)
            vx, vy = (ex / d * step / T, ey / d * step / T) if d >= self.fine_tol else (0.0, 0.0)
            wz = eyaw / T if abs(eyaw) >= self.fine_yaw_tol else 0.0
            tw = Twist()
            tw.linear.x, tw.linear.y, tw.angular.z = float(vx), float(vy), float(wz)
            t_end = time.monotonic() + T
            while time.monotonic() < t_end and not self.aborted():
                self.cmd.publish(tw)
                time.sleep(0.05)
            self.stop()
        return False, f'fine dock: not converged after {self.fine_iters} steps (last {last_d * 1000:.0f} mm)'

    def infer_zone(self, zones=None):
        """Zone whose pose is within 12 cm of the robot (and has a staging pose), else None."""
        try:
            zones = zones if zones is not None else self.load_zones()
            rx, ry, _ = self.robot_pose()
            for zn, zz in zones.items():
                for pz in (zz, zz.get('alt')):   # 'alt' = box-layout pose
                    if pz and math.hypot(rx - float(pz['x']), ry - float(pz['y'])) < 0.12 and self.staging_pose(zz)[3]:
                        return zn
        except Exception:
            pass
        return None

    def reanchor(self, zone, z=None):
        """Docked to the reference scan: publish the zone pose (z: that reference's pose) as /initialpose."""
        if not self.reanchor_amcl or self.dry_run:
            return ''
        z = z or self.load_zones().get(zone)
        if z is None:
            return ''
        try:
            rx, ry, ryaw = self.robot_pose()
            err = (math.hypot(float(z['x']) - rx, float(z['y']) - ry),
                   math.degrees(math.atan2(math.sin(float(z['yaw']) - ryaw), math.cos(float(z['yaw']) - ryaw))))
        except Exception:
            err = None
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = float(z['x']), float(z['y'])
        m.pose.pose.orientation.z = math.sin(float(z['yaw']) / 2)
        m.pose.pose.orientation.w = math.cos(float(z['yaw']) / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.02 ** 2      # 2 cm
        cov[35] = math.radians(2.0) ** 2  # 2 deg
        m.pose.covariance = cov
        self.initpose_pub.publish(m)
        if err is None:
            return '; AMCL re-anchored'
        self.get_logger().info(f'[fine] AMCL re-anchored to {zone} (AMCL was {err[0] * 100:.1f} cm / {err[1]:.1f} deg off)')
        return f'; AMCL re-anchored (was {err[0] * 100:.1f} cm / {err[1]:.1f} deg off)'

    # ---------------- goto ----------------
    def load_zones(self):
        path = os.path.expanduser(self.get_parameter('zones_file').value)
        with open(path) as f:
            return (yaml.safe_load(f) or {}).get('zones', {}) or {}

    # ---------------- arm poses (through /servo_controller, so TF stays in sync) ----------------
    def arm_to(self, name, wait=True):
        if self.aborted():
            return False, 'stopped'
        if name == self.arm_state:
            return True, 'arm already in ' + name
        if name == 'default':
            servos = DEFAULT_ARM_POSE
        elif name == 'view':
            servos = {f'id{i + 1}': v for i, v in enumerate(self.view_pulses)}
        elif name == 'wall':
            servos = {f'id{i + 1}': v for i, v in enumerate(self.wall_pulses)}
        else:
            try:
                poses_file = os.path.expanduser(self.get_parameter('arm_poses_file').value)
                with open(poses_file) as f:
                    servos = (yaml.safe_load(f) or {})[name]['servos']
            except Exception as e:
                return False, f'arm pose {name!r} not found in {poses_file}: {e}'
        msg = ServosPosition()
        msg.duration = float(self.arm_move_s)
        msg.position_unit = 'pulse'
        for i in range(1, 6):   # servos 1-5 only: never the gripper (a held cube stays held)
            p = int(servos[f'id{i}'])
            if not 0 <= p <= 1000:
                return False, f'arm pose {name} servo {i}={p} outside 0..1000'
            msg.position.append(ServoPosition(id=i, position=float(p)))
        if self.dry_run:
            self.manip._dry_send([(s.id, int(s.position)) for s in msg.position], msg.duration)
        else:
            self.arm_pub.publish(msg)
        self.get_logger().info(f'[arm] -> {name} ({self.arm_move_s:.1f} s{"" if wait else ", robot keeps moving"})')
        self.arm_state = name
        self.arm_done_at = time.time() + self.arm_move_s + 0.3
        if wait:
            self.arm_wait()
        return True, 'arm ' + name

    def arm_wait(self):
        """Block until the last arm move has finished (no-op if it already has)."""
        left = self.arm_done_at - time.time()
        if left > 0:
            self.skill_abort.wait(left)   # returns early on /skill/stop (the servos still finish)
        return max(0.0, left)

    @staticmethod
    def _match_failed(msg):
        return 'poor scan match' in msg or 'scan match says' in msg

    def front_gap(self):
        """Robot front -> nearest lidar point straight ahead (|y| < desk_probe_hw), None if nothing there
        (the desk is inside the lidar's ~7.5 cm front blind zone)."""
        pts = self.fresh_points()
        if pts is None or len(pts) == 0:
            return None
        m = (pts[:, 0] > self.hl - 0.02) & (np.abs(pts[:, 1]) < self.desk_probe_hw) & (pts[:, 0] < self.hl + 1.0)
        if np.count_nonzero(m) < 3:
            return None
        return float(np.percentile(pts[m, 0], 10)) - self.hl

    def fallback_dock(self, zone, z):
        """No reference scan matches: STAY at the AMCL dock. No forward creep on a lidar guess any more:
        2026-12-08 it drove at a far wall into a desk, 2026-12-10 it took a point 13 cm ahead (a desk leg, the
        lidar looks under the desk top) for the desk front and drove 11 cm onto the desk."""
        g = self.front_gap()
        return True, ('approx. dock (AMCL only' + ('' if g is None else f'; lidar first hit {g * 100:.0f} cm ahead')
                      + '): record this desk layout with zone_recorder')

    def wall_drive(self, need=None, target=None, slide=0.0):
        """Drive `need` m forward (negative: back), MEASURED on the depth camera's distance to the wall behind the
        desk while moving (30 Hz), not on odometry: the base moves in jumps at these speeds and the laser sees
        nothing useful at a box desk. Arm in the view pose (camera over the robot, wall in the upper image).
        (really moved m, message) or (None, why) when the wall cannot be measured."""
        q = arm.pulses_to_q(self.wall_pulses)
        try:
            self.manip._move(q, 1.2)
        except RuntimeError as e:
            return None, f'arm: {e}'
        time.sleep(0.5)
        vals = []
        for _ in range(6):
            w, _n = self.manip.wall_range()
            if w is not None:
                vals.append(w)
            time.sleep(0.07)
        if len(vals) < 3:
            return None, 'wall not measurable by depth'
        w0 = float(np.median(vals))
        if target is not None:                 # stop when the wall reads `target` (the recorded reading)
            need = w0 - target
        need = max(-0.05, min(0.30, need))
        target, t_end, lost, w = w0 - need, time.monotonic() + 14.0, 0.0, w0
        sign = 1.0 if need > 0 else -1.0
        guard = False
        # slide: metres to the LEFT to cover WHILE driving in (the base is omni), so the robot arrives in front
        # of the opening; spread over the time the forward part takes, at most 6 cm/s
        t_fwd = max(abs(need) / 0.04, 0.5)
        vy = max(-0.06, min(0.06, slide / t_fwd)) if abs(slide) >= 0.01 else 0.0
        t_slide = time.monotonic() + (abs(slide / vy) if vy else 0.0)
        while time.monotonic() < t_end and not self.aborted():
            wn, _n = self.manip.wall_range()
            if wn is None:
                lost += 0.05
                if lost > 0.4:
                    break
            else:
                lost, w = 0.0, wn
            rem = (w - target) * sign
            sliding = vy != 0.0 and time.monotonic() < t_slide
            if (rem <= 0.005 or abs(w0 - w) > abs(need) + 0.01) and not sliding:   # 5 mm early: the base coasts
                break
            tw = Twist()
            if rem > 0.005:
                tw.linear.x = sign * (0.04 if rem > 0.015 else 0.025)
            if sliding:
                tw.linear.y = vy
            self.cmd.publish(tw)
            time.sleep(0.05)
        self.stop()
        time.sleep(0.4)
        vals = [v for v in (self.manip.wall_range()[0] for _ in range(4)) if v is not None]
        w1 = float(np.median(vals)) if vals else w
        return w0 - w1, (f'wall {w0 * 100:.1f} -> {w1 * 100:.1f} cm (wanted {need * 100:+.1f} cm, moved {(w0 - w1) * 100:+.1f})'
                         + (' STOPPED by the lidar guard: desk edge at lidar height' if guard else ''))

    def hole_elsewhere(self, zone):
        """The zone that is known to hold the hole box, if it is NOT this one (there is exactly one box)."""
        world = getattr(self.manip, 'world', None)
        items = world.get('items', []) if isinstance(world, dict) else []
        for it in items:
            if it.get('label') == 'hole' and it.get('zone') and it.get('zone') != zone:
                return it.get('zone')
        for z_, kind in getattr(self.manip, 'zone_surface', {}).items():
            if kind == 'box' and z_ not in (zone, '_here'):
                return z_
        return None

    def zone_seen(self, zone):
        """The world model holds something of this zone (picture, cube, button): it has been looked at."""
        world = getattr(self.manip, 'world', None)
        items = world.get('items', []) if isinstance(world, dict) else []
        return any(it.get('zone') == zone and it.get('label') != 'hole' for it in items)

    def box_known(self, zone):
        world = getattr(self.manip, 'world', None)
        items = world.get('items', []) if isinstance(world, dict) else []
        return (self.manip.zone_surface.get(zone) == 'box'
                or any(it.get('label') == 'hole' and it.get('zone') == zone for it in items))

    def desk_line(self):
        """The desk front as the LIDAR sees it straight ahead: (gap robot front -> desk in m, how far the robot
        is turned against it in rad (+ = turn left to be parallel), n points) or None.
        The nearest thing within 12 cm either side of straight ahead, and the points up to 20 cm either side
        that lie on that same front (within 3 cm in depth): a straight-line fit."""
        pts = self.fresh_points()
        if pts is None or len(pts) == 0:
            self.get_logger().warn('[box] lidar: no fresh scan')
            return None
        px, py = pts[:, 0], pts[:, 1]
        m = (px > self.hl) & (px < 0.70) & (np.abs(py) < 0.12)
        if int(m.sum()) < 4:
            self.get_logger().warn(f'[box] lidar: only {int(m.sum())} points straight ahead within 70 cm')
            return None
        near = float(np.percentile(px[m], 15))
        m = (np.abs(py) < 0.20) & (px > near - 0.03) & (px < near + 0.03)
        if int(m.sum()) < 5 or np.ptp(py[m]) < 0.06:
            self.get_logger().warn(f'[box] lidar: front at {near * 100:.0f} cm has only {int(m.sum())} points '
                                   f'over {np.ptp(py[m]) * 100 if m.any() else 0:.0f} cm: no line')
            return None
        b, a = np.polyfit(py[m], px[m], 1)
        # A robot turned LEFT by t sees the desk front as x = a + tan(t) * y (its left end further away), so the
        # turn that makes it parallel is -atan(b). (Until 2026-12-12 03:07 this had the opposite sign: every
        # turn made it worse, -4, -7, -14, -20 deg, and the robot drove in 27 deg askew.)
        return float(a) - self.hl, float(-math.atan(b)), int(m.sum())

    def wall_read(self):
        """Wall distance with the camera level (median of 10 depth frames), arm moved there if needed."""
        try:
            self.manip._move(arm.pulses_to_q(self.wall_pulses), 1.2)
        except RuntimeError:
            return None
        time.sleep(0.6)
        vals = [v for v in (self.manip.wall_range()[0] for _ in range(10)) if v is not None]
        return float(np.median(vals)) if len(vals) >= 5 else None

    def wall_record(self):
        """scan_zone "wall_record" (called by zone_recorder on 1r/2r/3r, robot parked where it should stand at
        the rotated desk): message = JSON {"wall": level-camera wall reading in m, "desk_gap": lidar or null}."""
        def f(_a, zone=None):
            w = self.wall_read()
            d = self.desk_line()
            self.manip.arm_default()
            if w is None:
                return False, 'wall not measurable by the depth camera from here'
            return True, json.dumps({'wall': round(w, 4), 'desk_gap': None if d is None else round(d[0], 3)})
        return self._manip(f, '')

    def recorded_wall(self, zone):
        """Wall reading recorded for this zone's rotated desk (zone_recorder 1r/2r/3r), else any zone's (the
        rotated desks all stand the same way: user), else None."""
        zones = self.load_zones()
        vals = []
        for z in [zone] + sorted(zones):
            zz = zones.get(z) or {}
            vals += [zz.get('wall'), (zz.get('alt') or {}).get('wall')]      # key w (newest intent) / keys 1r 2r 3r
        vals = [float(v) for v in vals if isinstance(v, (int, float)) and 0.25 < float(v) < 1.0]
        return vals[0] if vals else None

    def side_walls(self):
        """The two side walls of the zone's alcove as the LIDAR sees them beside / ahead of the robot:
        (y of the left wall, y of the right wall) in the robot frame (m; right is negative), or None.
        Recorded zone scans: 45-49 cm each side at the recorded poses (alcove ~92 cm wide)."""
        pts = self.fresh_points()
        if pts is None or len(pts) == 0:
            return None
        px, py = pts[:, 0], pts[:, 1]
        band = (px > -0.10) & (px < 0.50)
        left, right = py[band & (py > 0.20) & (py < 0.80)], py[band & (py < -0.20) & (py > -0.80)]
        if len(left) < 5 or len(right) < 5:
            return None
        yl, yr = float(np.median(left)), float(np.median(right))
        if not 0.70 < yl - yr < 1.15:              # not this alcove's two walls
            self.get_logger().warn(f'[box] lidar: side walls {yl * 100:.0f} / {yr * 100:.0f} cm do not look like the alcove')
            return None
        return yl, yr

    def box_approach(self, zone):
        """Pull up to the desk with the hole box. Two sensors, nothing else (user 2026-12-12):
        LIDAR: sees the desk front from the staging pose -> turn until the robot is PARALLEL to it, and read
        the gap to it. CAMERA, level at the wall: while the robot drives the last centimetres (the desk is then
        inside the lidar's 15 cm blind range) the wall depth says how far it has really moved.
        Stops box_gap before the desk. Returns a note for the goto message ('' = no box here)."""
        if not self.hole_dock_on or self.dry_run or not self.box_known(zone):
            return ''
        notes = []
        d, prev, turned, undo = None, None, 0.0, False
        for _ in range(4):                               # parallel to the desk
            if self.aborted():
                return 'stopped'
            d = self.desk_line()
            for _try in range(2):                        # the scan topic stalls now and then: look again
                if d is not None or self.aborted():
                    break
                time.sleep(0.5)
                d = self.desk_line()
            if d is None:
                break
            gap, yaw, n = d
            if abs(yaw) < math.radians(1.5):
                break
            if prev is not None and abs(yaw) > abs(prev) + math.radians(1.0):
                # a turn must make it better. Worse = something is wrong: turn back what was turned and stop turning
                self.get_logger().error(f'[box] turning made it WORSE ({math.degrees(prev):+.1f} -> {math.degrees(yaw):+.1f} deg): undoing')
                yaw, undo = -turned, True
            prev = yaw
            yaw = max(-0.35, min(0.35, yaw))
            turned += yaw
            T = max(abs(yaw) / 0.3, 0.1)                 # one short turn on the spot, then the lidar looks again
            tw = Twist()
            tw.angular.z = float(yaw / T)
            t_end = time.monotonic() + T
            while time.monotonic() < t_end and not self.aborted():
                self.cmd.publish(tw)
                time.sleep(0.05)
            self.stop()
            time.sleep(0.3)
            if undo:
                notes.append(f'turning made it worse: turned back {math.degrees(yaw):+.0f} deg, not made parallel')
                d = self.desk_line()
                break
            notes.append(f'turned {math.degrees(yaw):+.0f} deg to be parallel to the desk')
        # 2026-12-12 02:36: the lidar line was not found once and the robot simply stayed 18 cm out, although the
        # wall reading was recorded. The camera part does not depend on the lidar part.
        ref = self.recorded_wall(zone)
        if d is None:
            notes.append('lidar does not see the desk front (not made parallel)')
            if ref is None:
                return '; '.join(notes) + ': staying here'
            need = 0.0
        else:
            gap, yaw, n = d
            need = gap - self.box_gap
            notes.append(f'lidar: desk {gap * 100:.1f} cm ahead, {math.degrees(yaw):+.1f} deg off parallel')
        # CENTRE between the alcove's two side walls, by LIDAR (user 2026-12-12): the offset is driven sideways
        # together with the forward part (the base is omni)
        slide = 0.0
        sw = self.side_walls()
        if sw is None:
            notes.append('lidar does not see both side walls: centring on the opening after the drive-in')
        else:
            yl, yr = sw
            slide = max(-0.20, min(0.20, (yl + yr) / 2.0))
            notes.append(f'side walls {yl * 100:.1f} cm left / {-yr * 100:.1f} cm right: '
                         + (f'sliding {slide * 100:+.1f} cm (left +) while driving in' if abs(slide) >= 0.01 else 'centred'))
        if ref is not None:
            # the spot was RECORDED (zone_recorder 1r/2r/3r): drive until the level camera reads the same wall
            # distance, plus wall_clearance
            ref += self.wall_clearance
            moved, wm = self.wall_drive(target=ref, slide=slide)
            notes.append(f'to the recorded wall reading + {self.wall_clearance * 1000:.0f} mm = {ref * 100:.1f} cm: '
                         + (wm if moved is not None else f'NOT possible ({wm})'))
            if moved is not None:
                return '; '.join(notes + self.centre_on_opening(ref))
        if need > 0.005:
            moved, wm = self.wall_drive(min(need, 0.30), slide=slide)
            if moved is None:                            # no wall in the depth image: plain odometry
                px, py, pyaw = self.robot_pose()
                ok, m = self.creep_to(px + math.cos(pyaw) * need, py + math.sin(pyaw) * need, pyaw)
                notes.append(f'{need * 100:.1f} cm forward by odometry ({wm}): {m}')
            else:
                notes.append(wm)
        return '; '.join(notes + self.centre_on_opening(None))

    def centre_on_opening(self, ref):
        """Sideways: put the robot in front of the box OPENING (the box does not sit in the middle of the desk).
        Rest-pose picture -> where the opening is to the left / right -> slide sideways, look once more; then the
        wall distance is put right again (ref = recorded reading). Returns notes for the goto message."""
        notes = []
        top = self.manip.table_height + float(self.manip.p['hole_box_height'])
        slid = 0.0
        for _ in range(2):
            if self.aborted():
                break
            try:
                self.manip._move(arm.pulses_to_q(DEFAULT_PULSES), 1.0)
            except RuntimeError as e:
                notes.append(f'arm: {e}')
                break
            time.sleep(0.6)
            seen, _m = self.manip._box_in_view()
            if not seen:
                notes.append('opening not in view from the rest pose: not centred sideways')
                break
            hit = arm.ray_floor_hit(arm.fk(self.manip.io.joints(), 'cam'),
                                    np.linalg.inv(arm.CAM_K) @ np.array([*self.manip._box_px, 1.0]), top)
            if hit is None:
                break
            y = float(hit[1])
            if abs(y) < 0.015 or abs(y) > 0.15:
                notes.append(f'opening {y * 100:+.1f} cm to the left' + ('' if abs(y) < 0.015 else ': too far to slide'))
                break
            T = abs(y) / 0.06                              # slide sideways (the base is omni), then look again
            tw = Twist()
            tw.linear.y = 0.06 if y > 0 else -0.06
            t_end = time.monotonic() + T
            while time.monotonic() < t_end and not self.aborted():
                self.cmd.publish(tw)
                time.sleep(0.05)
            self.stop()
            time.sleep(0.3)
            slid += y
            notes.append(f'opening {y * 100:+.1f} cm to the left: slid sideways')
        if abs(slid) > 0.0 and ref is not None and not self.aborted():
            moved, wm = self.wall_drive(target=ref)
            if moved is not None and abs(moved) > 0.004:
                notes.append('wall distance put right again: ' + wm)
        return notes

    def detect_layout(self, zone):
        """'box' if the lidar no longer sees the back wall straight ahead (desk rotated, hole box on it), else
        'normal'. None if the zone has no box reference. Works from the staging pose and from the dock."""
        if not any(lay == 'box' for lay, _, _ in self.zone_refs(zone)):
            return None
        cur = self.fresh_points()
        if cur is None:
            return None
        n = int(((np.abs(cur[:, 1]) < 0.12) & (cur[:, 0] - self.hl > 0.18) & (cur[:, 0] - self.hl < 0.70)).sum())
        return 'normal' if n >= 8 else 'box'

    def set_footprint(self, carrying):
        hl, hw = float(self.hl), float(self.hw)
        pts = [(hl, hw), (hl, -hw), (-hl, -hw)]
        if carrying and len(self.carry_tail) == 2:
            tx, tw = float(self.carry_tail[0]), float(self.carry_tail[1])
            pts += [(-hl, -tw), (tx, -tw), (tx, tw), (-hl, tw)]
        pts.append((-hl, hw))
        m = Polygon(points=[Point32(x=x, y=y, z=0.0) for x, y in pts])
        # The ROUTE planner (global costmap) gets a footprint as wide as the robot is long (plan_half_width 0.16 m):
        # it then only plans through openings the robot fits whatever way it is turned. 2026-12-17, obstacle in
        # the doorway a little left of centre: the planner sent the robot through the 31 cm side (shorter), where
        # the local planner could not get a 25 cm robot through ("Failed to make progress"), although the other
        # side was 43 cm wide. The LOCAL costmap keeps the true 32 x 25 cm footprint.
        pw = max(hw, float(self.plan_half_width))
        mg = Polygon(points=[Point32(x=x, y=(math.copysign(pw, y) if abs(abs(y) - hw) < 1e-6 else y), z=0.0) for x, y in pts])
        for pub in self.fp_pubs:
            pub.publish(mg if 'global' in pub.topic_name else m)

    def map_fit(self):
        """Share of the lidar hits (within 2 m) that lie within 10 cm of a wall of the saved map at the pose AMCL
        gives; None = cannot tell. Recorded zone scans: 0.93-1.00 at the right pose, 0.00-0.05 at a wrong zone."""
        if self.map is None:
            return None
        pts = self.scan_points_base()
        if pts is None or len(pts[0]) < 40:
            return None
        if getattr(self, '_map_tree', None) is None or self._map_tree[0] is not self.map:
            from scipy.spatial import cKDTree
            self._map_tree = (self.map, cKDTree(np.c_[self.map[0], self.map[1]]))
        x, y, th = self.robot_pose()
        c, s = math.cos(th), math.sin(th)
        m = np.c_[x + pts[0] * c - pts[1] * s, y + pts[0] * s + pts[1] * c]
        return float((self._map_tree[1].query(m)[0] < 0.10).mean())

    def fit_search(self, span=0.5, yaw_span=30.0):
        """Best (fit, x, y, yaw) of the lidar against the map within span m / yaw_span deg of the AMCL pose
        (5 cm / 5 deg grid, then 1 cm / 1 deg around the best); None if it cannot be computed."""
        pts = self.scan_points_base()
        if self.map is None or pts is None or len(pts[0]) < 40 or self.map_fit() is None:
            return None
        tree = self._map_tree[1]
        x0, y0, th0 = self.robot_pose()
        P = np.c_[pts[0], pts[1]]

        def best_of(xs, ys, ths):
            out = (-1.0, x0, y0, th0)
            for th in ths:
                c, s_ = math.cos(th), math.sin(th)
                R = np.c_[P[:, 0] * c - P[:, 1] * s_, P[:, 0] * s_ + P[:, 1] * c]
                for x in xs:
                    for y in ys:
                        f_ = float((tree.query(R + [x, y])[0] < 0.07).mean())
                        if f_ > out[0]:
                            out = (f_, x, y, th)
            return out
        b = best_of(x0 + np.arange(-span, span + 0.01, 0.05), y0 + np.arange(-span, span + 0.01, 0.05),
                    th0 + np.radians(np.arange(-yaw_span, yaw_span + 0.1, 5.0)))
        b = best_of(b[1] + np.arange(-0.04, 0.041, 0.01), b[2] + np.arange(-0.04, 0.041, 0.01),
                    b[3] + np.radians(np.arange(-4.0, 4.1, 1.0)))
        return b

    def localisation_ok(self):
        """Before driving: does the lidar fit the map where AMCL says the robot is?
        2026-12-17 21:52: navigation had been started with the robot at a desk, AMCL sat at its start value (home),
        nobody set the position; the mission drove off backwards at full speed into a wall. Now: lidar does not fit
        the map -> if it fits the scan recorded at `home`, the position is set from that; else no driving."""
        if self.dry_run or not bool(self.get_parameter('loc_check').value):
            return True, ''
        try:
            fit = self.map_fit()
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'[loc] check not possible: {e}')
            return True, ''
        lim = float(self.get_parameter('loc_min_fit').value)
        if fit is None or fit >= lim:
            return True, ''
        self.get_logger().warn(f'[loc] only {fit:.0%} of the lidar fits the map at the pose AMCL gives: checking the start spot')
        # 2026-12-18 01:20: the robot had been put down 30 cm beside the start spot; the mission was refused 20 times
        # although the lidar fitted the map 87 % one step to the side. So first: look for the pose NEAR the AMCL one
        # (50 cm, 30 deg) where the lidar fits the map; a clear fit there (>= 75 %) sets the map position.
        try:
            near = self.fit_search()
        except Exception as e:  # noqa: BLE001
            near = None
            self.get_logger().warn(f'[loc] search not possible: {e}')
        if near is not None and near[0] >= 0.75:
            f2, nx, ny, nth = near
            m = PoseWithCovarianceStamped()
            m.header.frame_id = 'map'
            m.header.stamp = self.get_clock().now().to_msg()
            m.pose.pose.position.x, m.pose.pose.position.y = nx, ny
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(nth / 2), math.cos(nth / 2)
            cov = [0.0] * 36
            cov[0] = cov[7] = 0.03 ** 2
            cov[35] = math.radians(4) ** 2
            m.pose.covariance = cov
            self.initpose_pub.publish(m)
            time.sleep(2.5)
            self.get_logger().warn(f'[loc] the lidar fits the map {f2:.0%} at ({nx:.2f}, {ny:.2f}, {math.degrees(nth):.0f} deg), '
                                   f'near the pose AMCL gave: map position set to it')
            return True, 'map position corrected from the lidar'
        cur, home = self.fresh_points(), self.load_zones().get('home')
        for lay, ref, pose in (self.zone_refs('home') if cur is not None and home else []):
            x, y, th, rmse, frac = icp_2d(cur, ref)
            if rmse <= 0.03 and frac >= 0.5:
                hy = float(pose['yaw'])
                c, s = math.cos(hy), math.sin(hy)
                z = {'x': float(pose['x']) + c * x - s * y, 'y': float(pose['y']) + s * x + c * y, 'yaw': hy + th}
                m = PoseWithCovarianceStamped()
                m.header.frame_id = 'map'
                m.header.stamp = self.get_clock().now().to_msg()
                m.pose.pose.position.x, m.pose.pose.position.y = z['x'], z['y']
                m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(z['yaw'] / 2), math.cos(z['yaw'] / 2)
                cov = [0.0] * 36
                cov[0] = cov[7] = 0.02 ** 2
                cov[35] = math.radians(3) ** 2
                m.pose.covariance = cov
                self.initpose_pub.publish(m)
                time.sleep(2.5)
                self.get_logger().warn(f'[loc] the lidar fits the scan recorded at home ({frac:.0%}): map position set to '
                                       f'({z["x"]:.2f}, {z["y"]:.2f}, {math.degrees(z["yaw"]):.0f} deg)')
                return True, 'map position set from the start-spot scan'
        return False, (f'the robot does not know where it is: only {fit:.0%} of the lidar fits the map at its map '
                       f'position. Put it on the start spot or set its position, then send the command again')

    def wait_localised(self, timeout=25.0):
        """Wait until the lidar delivers scans again and map <- base_footprint can be looked up.
        2026-12-10: the robot pressed its lidar against a desk, it stopped spinning for ~25 s, AMCL's
        transform went stale, every goto failed at once with a TF ExtrapolationException and two zones were skipped."""
        t_end, warned = time.time() + timeout, False
        while time.time() < t_end and not self.aborted():
            try:
                self.robot_pose()
                if self.dry_run or (self.scan is not None and time.monotonic() - self.scan_time < 2.0):
                    return True
            except Exception:  # noqa: BLE001  (tf2 Lookup/Extrapolation while AMCL catches up)
                pass
            if not warned:
                self.get_logger().warn('[goto] waiting for the lidar / localisation (no fresh scan or map transform)')
                warned = True
                if not self.dry_run and (self.scan is None or time.monotonic() - self.scan_time > 2.0):
                    time.sleep(1.0)
                    self.lidar_unstick('before goto')
            time.sleep(0.3)
        return False

    def goto(self, zone):
        # "<zone> view": stop ~view_dist back, camera on the zone, no docking ("view front": never the rear camera)
        force_front = zone.endswith(' view front')
        if force_front:
            zone = zone[:-6]
        view = zone.endswith(' view')
        if view:
            zone = zone[:-5].strip()
        if not self.wait_localised():
            return False, ('localisation not available: no fresh lidar scan or map transform for 25 s '
                           '(is the lidar spinning? it stops when pressed against a desk)')
        ok, why = self.localisation_ok()
        if not ok:
            return False, why
        self._lidar_track = None
        self.manip.clear_anchor()   # leaving the desk: the frozen map <- odom no longer applies
        carrying = bool(getattr(self.manip, 'holding', None))
        self.set_footprint(carrying)
        if carrying:
            self.get_logger().info('[goto] carrying a cube: footprint with rear tail')
        zones = self.load_zones()  # re-read each call so re-recorded zones apply immediately
        if zone not in zones:
            return False, f'unknown zone {zone!r}; known: {sorted(zones)}'
        t0 = time.time()
        steps = []
        # skill_server (re)started while the robot sits docked at a zone: it doesn't remember that,
        # so infer it from the pose (Nav2 can't start from inside its own buffer)
        if self.docked_at is None:
            zn = self.infer_zone(zones)
            if zn:
                self.docked_at = zn
                steps.append(f'robot found docked at {zn}')
        # already docked at this zone (e.g. a mission's first exploration goto): don't drive, just
        # re-check the position by scan matching. Driving off would start Nav2 inside its own buffer.
        if self.docked_at == zone and not view:
            if self.arm_state == 'manip':
                ok, msg = self.manip.arm_default()
                if not ok:
                    return False, f'arm not in a known pose and {msg}'
                self.arm_state = 'default'
            self.arm_to(self.zone_pose, wait=True)
            if self.detect_layout(zone) == 'box' or self.manip.zone_surface.get(zone) == 'box':
                # back wall hidden: nothing to match against; box desk: the robot stands where the camera put it,
                # closer than the recorded pose (a scan match would pull it back out of the arm's reach)
                self.dock_exact[zone] = False
                self.at_zone = zone
                return True, f'already at {zone} (back wall hidden: no scan match)'
            ok, msg = self.fine_dock(zone)
            if ok:
                self.at_zone = zone
                self.dock_exact[zone] = True
                return True, f'already at {zone} ({msg})'
            if self._match_failed(msg):   # re-docking would just fail the same way
                self.dock_exact[zone] = False
                self.at_zone = zone
                return True, f'already at {zone} (approx.: {msg})'
            steps.append(f're-check failed: {msg}; re-docking')
        self.at_zone = None

        # a manipulation skill left the arm somewhere unknown: collision-checked path back to default
        # first, never a blind swing to 'nav'
        if self.arm_state == 'manip':
            ok, msg = self.manip.arm_default()
            if not ok:
                return False, f'arm not in a known pose and {msg}'
            self.arm_state = 'default'

        # arm to the driving pose: camera looks backward, covering the lidar's blind rear
        # (sweep checked collision-free with arm.path_free; never > 3 mm past the front edge)
        ok, msg = self.arm_to(self.drive_pose, wait=False)   # swings while we undock / drive off
        if not ok:
            return False, msg

        # 0. undock from the zone we're docked in (including this one if the re-check above failed),
        # so Nav2 doesn't start inside its buffer. docked_at is cleared only once we are out: a failed
        # undock must not make the next goto think it starts in open space.
        if self.docked_at and self.docked_at in zones:
            sx, sy, syaw, staged = self.staging_pose(zones[self.docked_at])
            if staged:
                ok, msg = self.creep_to(sx, sy, syaw)
                steps.append(f'undock {self.docked_at}: {msg}')
                if not ok:
                    return False, '; '.join(steps)
            self.docked_at = None

        # 1. Nav2 to the staging pose (or straight to the zone if it is already clear)
        z = zones[zone]
        if view:
            vx, vy, vyaw, back = self.view_pose(z)
            # The picture can also be taken BACKWARDS: in the driving pose the camera looks out of the rear
            # (upside down; the VLM turns the image). Used when it saves most of a turn (user 2026-12-11).
            try:
                cur_yaw = self.robot_pose()[2]
            except Exception:  # noqa: BLE001
                cur_yaw = vyaw
            rear = (self.view_rear_ok and not force_front
                    and abs(wrap(vyaw + math.pi - cur_yaw)) + math.radians(60) < abs(wrap(vyaw - cur_yaw)))
            if rear:
                vyaw = wrap(vyaw + math.pi)
            aim = self.drive_pose if rear else 'view'
            ok, msg = self.nav_squeeze(vx, vy, vyaw, near_cb=lambda: self.arm_to(aim, wait=False),
                                  near_dist=self.arm_near_dist)
            if not ok:
                return False, f'nav to the view pose of {zone}: {msg}'
            # Nav2 is accepted when it stalls within 10 cm of the goal, whatever the heading: 2026-12-11 the
            # zone_2 picture was taken 90 deg off (a wall panel). Turn to the wanted heading before the picture.
            px, py, pyaw = self.robot_pose()
            if abs(wrap(vyaw - pyaw)) > math.radians(6):
                ok, m = self.creep_to(px, py, vyaw)
                steps.append(f'turned {math.degrees(wrap(vyaw - pyaw)):+.0f} deg to face the zone: {m}')
                if not ok:
                    return False, f'view pose of {zone}: ' + '; '.join(steps)
            self.arm_to(aim, wait=False)
            self.arm_wait()
            self.view_rear = rear
            return True, (f'at the view pose of {zone}, {back * 100:.0f} cm back, {"REAR camera" if rear else "front camera"}, '
                          f'in {time.time() - t0:.1f}s (' + '; '.join(steps + ['not docked']) + ')')
        sx, sy, syaw, staged = self.staging_pose(z)
        if staged:
            self.get_logger().info(
                f'[goto] staging {math.hypot(sx - z["x"], sy - z["y"]) * 100:.0f} cm from {zone}')
        # arm back to the zone pose WHILE approaching (camera obstacles pause by themselves once the
        # arm leaves 'nav'); started arm_switch_distance before the staging pose, so no stop for it
        # A zone KNOWN to carry the hole box (exploration picture / earlier scan): the camera goes LEVEL at the wall
        # already on the way in, and from the staging pose the robot drives in on the wall depth alone (user
        # 2026-12-12: "it knew the box was at zone 3: why is the camera not straight as it goes in?")
        box_here = staged and self.hole_dock_on and not self.dry_run and zone != 'home' and self.box_known(zone)
        aim = 'wall' if box_here else self.zone_pose     # camera level at the wall on the way in
        ok, msg = self.nav_squeeze(sx, sy, syaw, near_cb=lambda: self.arm_to(aim, wait=False),
                              near_dist=self.arm_near_dist)
        if not ok:
            return False, f'nav to {"staging of " if staged else ""}{zone}: {msg}'
        steps.append(f'nav {time.time() - t0:.1f}s')
        self.arm_to(aim, wait=False)   # no-op if already triggered (short trips)

        # 2. dock: final straight approach with a 1 cm lidar buffer
        # Which desk layout? In the box layout the scan match cannot fix the forward position (only the two
        # side walls are visible), so the robot goes all the way to the pose recorded for that layout
        # (zone_recorder 1r/2r/3r) on AMCL and the scan match only corrects sideways + yaw.
        box = no_wall = False
        if staged:
            lay = self.detect_layout(zone)
            no_wall = lay == 'box'
            other = self.hole_elsewhere(zone) if no_wall else None
            if no_wall and not other and not self.box_known(zone) and self.zone_seen(zone):
                # 2026-12-18 00:51, zone_3 (button desk, no hole box anywhere in the arena): 0 points counted on the
                # back wall -> no laser match -> AMCL dock, the robot stood far from the desk. The exploration
                # picture of this zone showed its items and NO hole: plain desk, the laser match runs.
                other = 'no zone (the exploration saw this desk without a hole)'
            if other:
                # Few lidar points on the back wall, but the ONE hole box stands in another zone: this is a plain
                # desk, so the laser match must run. (2026-12-17 20:59, zone_2 with its pose re-recorded further
                # back: "back wall not visible" -> no laser match -> the robot stopped ~10 cm from the desk and the
                # arm could not reach.)
                no_wall, lay = False, 'normal'
                steps.append(f'few lidar points on the back wall, but the hole box is in {other}: plain desk, laser match')
            if lay:
                self.zone_layout[zone] = lay
                self.manip.zone_layout = dict(self.zone_layout)
            if no_wall:
                # No back wall in the lidar scan: the hole box is on this desk OR something just blocks the view.
                # A box is believed only if an earlier scan of this zone had Gemini see a hole (manip.zone_surface).
                box = self.manip.zone_surface.get(zone) == 'box' and isinstance(z.get('alt'), dict)
                steps.append('back wall not visible' + (', hole box known here' if box else ''))
        zd = z['alt'] if box else z
        if staged:
            # ALWAYS stop coarse_standoff short of the AMCL target along the approach line. (For one hour on
            # 2026-12-10 this went all the way when the back wall was not visible: AMCL was cm off and the robot
            # pushed its lidar into the desk edge until it stopped spinning.)
            zx, zy = float(zd['x']), float(zd['y'])
            ax, ay = zx - sx, zy - sy
            al = math.hypot(ax, ay)
            # A desk known to carry the hole box is rotated: its edge is NOT where the recorded pose expects it
            # (2026-12-12: the creep ran up to the desk before the guard stopped it). Stop well short; the wall
            # depth does the rest (box_approach).
            # ... so the creep only lines the robot up AT the staging pose (heading, sideways)
            back = al if box_here else min(self.coarse_standoff, al)
            cx, cy = (zx - ax / al * back, zy - ay / al * back) if al > 1e-6 else (zx, zy)
            # box desk: heading of the staging pose (the lidar makes it parallel next), never a recorded 'alt' heading
            ok, msg = self.creep_to(cx, cy, syaw if box_here else float(zd['yaw']))
            steps.append(f'dock: {msg}')
            if not ok:
                return False, f'{zone}: ' + '; '.join(steps)
            self.docked_at = zone
        # 3. fine dock: scan matching to the reference scan (mm, independent of AMCL).
        # The reference scans were recorded in the zone arm pose: make sure it has arrived.
        waited = self.arm_wait()
        if waited > 0.05:
            steps.append(f'waited {waited:.1f}s for arm')
        if no_wall:
            # Replay on the recorded scans (2026-12-10): with the back wall hidden the scan match recovers NOTHING
            # (forward off by the full 8 cm offset, sideways 2-3 cm, yaw 4-5 deg) while reporting 93-100 % inliers,
            # and with a desk edge in view it is 12-17 cm wrong forward. So no scan match then: AMCL dock, 4 cm short.
            ok, msg = True, 'no scan match (back wall hidden): AMCL dock'
        elif staged and self.hole_dock_on and not self.dry_run and zone != 'home' and self.box_known(zone):
            ok, msg = True, 'box desk: no laser match (it would pull the robot to the plain-desk spot)'
        else:
            ok, msg = self.fine_dock(zone)
        steps.append(msg)
        if not ok and self._match_failed(msg):
            self.get_logger().warn(f'[goto] {zone}: {msg} -> staying at the AMCL dock')
            ok, msg = self.fallback_dock(zone, z)
            steps.append(msg)
        if not ok:
            return False, f'{zone}: ' + '; '.join(steps)
        self.dock_exact[zone] = msg.startswith('fine ') and not msg.startswith('fine dock')
        self.at_zone = zone
        # the hole box on this desk (wall hidden or not: 2026-12-11 the robot docked "normally" at the box desk
        # and the opening was 4 cm out of reach): its opening and its front edge say how close to go
        if zone != 'home':
            note = self.box_approach(zone)
            if note:
                steps.append(note)
            if note or self.arm_state == 'wall':
                if not self.manip.at_default():
                    self.manip.arm_default()
                self.arm_state = 'default' if self.manip.at_default() else 'manip'
        return True, f'reached {zone} in {time.time() - t0:.1f}s (' + '; '.join(steps) + ')'


def main():
    rclpy.init()
    node = SkillServer()
    # 8 threads: a running skill (1) + a waiting 2nd call (1) + /skill/stop + Nav2/VLM futures + sensor subs
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    try:
        node.stop()          # may fail if Ctrl+C already shut ROS down
    except Exception:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()

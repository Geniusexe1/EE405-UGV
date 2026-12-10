"""JetRover arm geometry (pure numpy, no ROS) + a thin ROS I/O wrapper.

Frames
------
* ``base``   = ``base_footprint`` (floor under the robot centre, x forward, z up). The arm chain below is
  copied from the URDF (``simulations/jetrover_description``) and is the same chain as
  ``manipulation_experiment/manipulation/kinematics.py`` (validated in the IQL/grasp labs).
* ``cam``    = RGB optical frame of the Dabai camera on link4 (x right, y down, z forward). Equals the
  lab's ``forward_kinematics(q, 'cam')`` and the URDF TF chain link4 -> depth_cam_link -> optical.
* ``tcp``    = closed-gripper fingertip (0.113 m past joint 5, measured in the lab).

Joint angles q (rad) <-> servo pulses p:  q = (500 - p) * 240deg / 1000  (servos 1-5, all "flipped",
same as servo_controller.yaml and kinematics_utils.pulse2angle).

Arm-plane convention used by the analytic IK: joints 2-4 rotate about +y, so the direction of link k
is (sin a_k, cos a_k) in (r, z), with a2 = q2, a3 = q2+q3, a4 = q2+q3+q4 measured from vertical-up.
The tool points straight down at a4 = pi; a4 = pi - tilt leans the tip away from the robot.
"""
import math
import threading
import time

import numpy as np

# ---------------- geometry (metres, from the URDF) ----------------
BASE_Z = 0.11609108215767461              # base_footprint -> base_link
J1_XYZ = np.array([0.0251328065010765, 0.0, BASE_Z + 0.0774026880954513])
L1 = 0.0338648012164686                   # joint1 -> joint2 (vertical)
L2 = 0.129416446394797                    # joint2 -> joint3
L3 = 0.129444631186569                    # joint3 -> joint4
L45 = 0.0544833339503674                  # joint4 -> joint5
TCP_OFF = 0.113                           # joint5 -> fingertip (closed gripper)
L4 = L45 + TCP_OFF                        # joint4 -> tcp
SHOULDER = J1_XYZ + np.array([0, 0, L1])  # joint2 position (independent of q1)
# camera optical frame in link4 per the URDF (== lab T_joint4_cam_offset)
T_J4_CAM_URDF = np.array([[0., 1., 0., -0.0507060266977644],
                          [-1., 0., 0., 0.],
                          [0., 0., 1., 0.065013484],
                          [0., 0., 0., 1.]])
T_J4_CAM = T_J4_CAM_URDF.copy()
# The REAL camera does not look where the URDF says. Measured 2026-12-11 on the hole box (30 mm cube top and the
# 33 mm opening as rulers, 5 look poses): with the URDF camera both look 40 % too big and sit 3-5 cm apart from
# look to look. With the camera pitched 11.5 deg (about its image x axis) and 25 mm further along its view
# axis, both have their real size in every look and agree to 2-5 mm (fit rms 12 -> 1.8 mm). A pure shift of the
# camera (60 mm) fits the box equally well but makes the 12 desk calibration points say "the gripper lands
# 5 cm short", which the tape checks of 12-04 rule out; with the pitch they say 2 cm (sd 4 mm). The same pitch
# explains "heights seen from the rest pose read 5-8 cm too high" and the 7.7 deg an agent measured on 12-02.
# The simulator renders from the URDF, so it passes zeros.
CAM_FIX_REAL = (0.0, 0.0, 0.0, 0.0)       # shift x, y, z (m, optical frame: right, down, forward), pitch (deg). 2026-12-11: the 11.5 deg was joint 3 hanging in its play (loose); tightened by the user -> back to the URDF until re-measured


# Joint 3 (elbow) zero error: REAL angle = commanded angle + J3_OFFSET. 2026-12-11: the joint had ~10 deg of play
# (found with the cube top / hole opening as rulers: everything looked 40 % too big); after the user tightened it
# no play is left but the horn sits 3.7 deg off (fit over 5 looks, rms 2.3 mm). ArmIO subtracts it from every
# command and adds it to every joint reading, so FK / IK / the camera pose all work with the REAL angle.
J3_OFFSET = 0.0                           # rad; set by skill_server (param j3_offset_deg)


def set_cam_fix(fix):
    """Correct the camera pose relative to the URDF mount: ``fix`` = (dx, dy, dz, pitch_deg) in the optical
    frame. skill_server calls this at start-up (param cam_fix); config/arm_calib.yaml must have been measured
    (or converted, scripts/recalib_camera.py) with the same value."""
    global T_J4_CAM
    dx, dy, dz, pitch = [float(v) for v in fix]
    a = math.radians(pitch)
    D = np.array([[1., 0., 0., dx],
                  [0., math.cos(a), -math.sin(a), dy],
                  [0., math.sin(a), math.cos(a), dz],
                  [0., 0., 0., 1.]])
    T_J4_CAM = T_J4_CAM_URDF @ D


def cam_fix():
    """The correction in use, as (dx, dy, dz, pitch_deg)."""
    D = np.linalg.inv(T_J4_CAM_URDF) @ T_J4_CAM
    return [float(D[0, 3]), float(D[1, 3]), float(D[2, 3]), math.degrees(math.atan2(D[2, 1], D[1, 1]))]


TICK = math.radians(240.0) / 1000.0       # rad per pulse
PULSE_MIN, PULSE_MAX = 60, 940            # stay away from the +-120 deg hard ends
GRIPPER_ID = 10
GRIPPER_OPEN = 120
GRIPPER_CLOSE = 550
GRIPPER_HELD_MAX = 524                    # read < this after closing = something is held
# (hardware 2026-12-05: held 506-514, closed on nothing 530-533 -> 531 let a miss count as held)
GRIPPER_EMPTY_MIN = 160                   # read > this = it actually closed (not stuck open)

# Camera intrinsics (yolo_detector/checkpoints/camera_calibration.npz, 640x360 RGB)
CAM_K = np.array([[364.903, 0., 319.560], [0., 365.013, 180.165], [0., 0., 1.]])
CAM_W, CAM_H = 640, 360


def pulses_to_q(p):
    return (500.0 - np.asarray(p, dtype=float)) * TICK


def q_to_pulses(q):
    return np.rint(500.0 - np.asarray(q, dtype=float) / TICK).astype(int)


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.]])


def _tz(d):
    T = np.eye(4)
    T[2, 3] = d
    return T


def fk_all(q):
    """Return dict of 4x4 poses in base: j2, j3, j4, j5, tcp, cam."""
    q = np.asarray(q, dtype=float)
    T = np.eye(4)
    T[:3, 3] = J1_XYZ
    T = T @ _rz(-q[0])                    # joint1 axis is -z
    T = T @ _tz(L1) @ _ry(q[1])
    j2 = T.copy()
    T = T @ _tz(L2) @ _ry(q[2])
    j3 = T.copy()
    T = T @ _tz(L3) @ _ry(q[3])
    j4 = T.copy()
    T = T @ _tz(L45) @ _rz(-q[4])         # joint5 axis is -z
    j5 = T.copy()
    tcp = T @ _tz(TCP_OFF)
    return {'j2': j2, 'j3': j3, 'j4': j4, 'j5': j5, 'tcp': tcp, 'cam': j4 @ T_J4_CAM}


def fk(q, target='tcp'):
    return fk_all(q)[target]


def in_limits(q, lo=PULSE_MIN, hi=PULSE_MAX):
    """Soft limits for IK solutions; named vendor poses (e.g. default id3 = 0) use lo=0, hi=1000."""
    p = 500.0 - np.asarray(q, dtype=float) / TICK
    return bool(np.all((p[:5] >= lo) & (p[:5] <= hi)))


# ---------------- collision checks (very conservative boxes) ----------------
FLOOR_MARGIN = 0.008          # tcp may go this low (fingertips) -- callers clamp targets anyway
BODY_FRONT_X = 0.19           # m, chassis front (33 cm long, centred) + ~2.5 cm margin
BODY_TOP_Z = 0.17             # m, below this height nothing may be inside the chassis box
BODY_HALF_W = 0.15


def collision_free(q, allow_low_tcp=True):
    """Check sample points on the arm against the floor and the robot body box."""
    P = fk_all(q)
    pts = [P['j3'][:3, 3], P['j4'][:3, 3], P['j5'][:3, 3], P['cam'][:3, 3], P['tcp'][:3, 3],
           0.5 * (P['j4'][:3, 3] + P['tcp'][:3, 3])]
    for i, p in enumerate(pts):
        floor = FLOOR_MARGIN if (i == 4 and allow_low_tcp) else 0.03
        if p[2] < floor:
            return False, f'arm point {i} below floor ({p[2]:.3f} m)'
        if p[2] < BODY_TOP_Z and p[0] < BODY_FRONT_X and abs(p[1]) < BODY_HALF_W and i >= 1:
            return False, f'arm point {i} inside robot body box ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})'
    return True, 'ok'


def path_free(q0, q1, n=12):
    """Servos move (roughly) linearly in joint space; check intermediate configurations."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    for t in np.linspace(0.0, 1.0, n):
        ok, why = collision_free(q0 + t * (q1 - q0))
        if not ok:
            return False, f'{why} at {t:.0%} of the move'
    return True, 'ok'


# ---------------- analytic IK ----------------
def ik_planar(r, z, a4, elbow=+1):
    """Joint 2-4 angles putting the tcp at (r, z) (r measured from the joint-1 axis, z in base)
    with tool direction a4. Returns (q2, q3, q4) or None."""
    wr = r - L4 * math.sin(a4)
    wz = z - L4 * math.cos(a4) - SHOULDER[2]
    d2 = wr * wr + wz * wz
    c3 = (d2 - L2 * L2 - L3 * L3) / (2 * L2 * L3)
    if c3 > 1.0 or c3 < -1.0:
        return None
    q3 = elbow * math.acos(c3)
    q2 = math.atan2(wr, wz) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
    q4 = a4 - q2 - q3
    return q2, q3, q4


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# Wrist-roll (servo 5) corrections for the REAL arm, set from skill_server params wrist_sign /
# wrist_offset_deg (scripts/wrist_test.py tells which values are needed):
WRIST_SIGN = 1.0      # -1 if the real wrist turns the opposite way to this model
WRIST_OFFSET = 0.0    # rad added to every wrist command (servo horn not square at pulse 500)


def ik(p, tilt=0.0, yaw=None, q5=None, elbow=+1):
    """TCP at base-frame point p, tool pointing down and leaning ``tilt`` rad away from the robot
    (tilt < 0 leans toward it). ``yaw`` = desired yaw (base frame) of the gripper x-axis, used
    modulo 90 deg (cube faces); or give q5 directly. Returns q (5,) or None."""
    dx, dy = p[0] - J1_XYZ[0], p[1] - J1_XYZ[1]
    q1 = math.atan2(-dy, dx)               # joint1 axis is -z
    r = math.hypot(dx, dy)
    sol = ik_planar(r, p[2], math.pi - tilt, elbow)
    if sol is None:
        return None
    q = np.array([q1, *sol, 0.0])
    if q5 is not None:
        q[4] = q5
    elif yaw is not None:
        # Wrist angle that puts the gripper x-axis (seen from above) on the cube's yaw, modulo 90 deg.
        # Solved numerically: when the tool LEANS (tilt > 0) the yaw seen from above does not change 1:1
        # with q5. The old closed form tested "sign +1 gives exactly yaw0 + d" with a 1e-3 tolerance,
        # which only holds at tilt 0, and otherwise fell back to sign -1: the wrist turned the WRONG WAY
        # for every tilted grasp (20-30 deg off = corner grabs, found on hardware 2026-12-08).
        def off(a5):
            T = fk(np.array([*q[:4], a5]))
            return (math.atan2(T[1, 0], T[0, 0]) - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4

        cands = np.radians(np.arange(-60.0, 60.1, 2.0))
        errs = np.array([abs(off(a5)) for a5 in cands])
        good = cands[errs < math.radians(4.0)]
        a5 = float(good[np.argmin(np.abs(good))]) if len(good) else float(cands[int(np.argmin(errs))])
        for _ in range(10):                      # secant refinement on the wrapped error
            e0 = off(a5)
            if abs(e0) < 1e-8:
                break
            e1 = off(a5 + 1e-3)
            slope = (e1 - e0) / 1e-3
            if abs(slope) < 1e-3:
                break
            a5 -= max(-0.2, min(0.2, e0 / slope))
        q[4] = WRIST_SIGN * a5
    q[4] = wrap(q[4] + WRIST_OFFSET)
    if not in_limits(q):
        return None
    return q


def ik_down(p, tilts=(0, 10, 20, 30, 40, 50), yaw=None, q5=None, check=True):
    """Most vertical tool tilt (deg list) that reaches p collision-free. Returns (q, tilt_deg) or (None, why)."""
    why = 'out of reach'
    for t in tilts:
        for elbow in (+1, -1):
            q = ik(p, math.radians(t), yaw=yaw, q5=q5, elbow=elbow)
            if q is None:
                continue
            err = np.linalg.norm(fk(q)[:3, 3] - np.asarray(p))
            if err > 1e-4:
                why = f'IK residual {err * 1000:.1f} mm'
                continue
            if check:
                ok, why = collision_free(q)
                if not ok:
                    continue
            return q, t
    return None, why


def ik_camera_look(target, cam_dist=0.20, tilts=(0, 10, 20, 30, 40, -10, -20), q5=0.0):
    """Collision-free arm pose whose camera optical axis passes through base-frame point ``target``
    at ``cam_dist`` metres from the camera, tool leaning ``tilt`` deg (first feasible of ``tilts``).
    Returns q or None."""
    tgt = np.asarray(target, float)
    for t in tilts:
        tilt = math.radians(t)
        p = tgt + np.array([0.0, 0.0, cam_dist - (L4 - T_J4_CAM[2, 3])])  # initial guess: tool down
        q = None
        for _ in range(15):
            q = ik(p, tilt, q5=q5)
            if q is None:
                break
            C = fk(q, 'cam')
            want = tgt - cam_dist * C[:3, 2]
            err = want - C[:3, 3]
            if np.linalg.norm(err) < 0.001:
                break
            p = p + err
        if q is None or not np.linalg.norm(err) < 0.002:
            continue
        if collision_free(q)[0]:
            return q
    return None


def project(q, p_base):
    """Pixel (u, v) and depth of base-frame point p seen from arm pose q (None if behind)."""
    C = fk(q, 'cam')
    pc = np.linalg.inv(C) @ np.append(np.asarray(p_base, float), 1.0)
    if pc[2] <= 0.05:
        return None
    uv = (CAM_K @ pc[:3])[:2] / pc[2]
    return uv[0], uv[1], pc[2]


def closeup_pose(target, margin_px=60, dist=(0.14, 0.40)):
    """Arm pose that looks at base-frame point ``target`` from close by (camera 14-40 cm away), with
    the point at least ``margin_px`` inside the image. Searches TCP hover heights / tilts / radial
    offsets and returns the most centred collision-free pose (q) or None."""
    tgt = np.asarray(target, float)
    phi = math.atan2(tgt[1] - J1_XYZ[1], tgt[0] - J1_XYZ[0])
    u = np.array([math.cos(phi), math.sin(phi), 0.0])
    best, best_score = None, None
    # 0.065 / 0.05: last resort for targets near the top of the arm's reach (cubes on the 8 cm hole box:
    # hardware 2026-12-10 "no close-up pose" for every spot on the box); tried last, so nothing else changes
    for h in (0.08, 0.10, 0.12, 0.15, 0.18, 0.065, 0.05):
        if best is not None and h < 0.08:
            break
        for t in (0, 10, 20, 30, -10, -20, 40):
            for off in (0.0, -0.03, -0.06, 0.03, -0.09):
                for elbow in (+1, -1):
                    q = ik(tgt + off * u + np.array([0, 0, h]), math.radians(t), q5=0.0, elbow=elbow)
                    if q is None or not collision_free(q)[0]:
                        continue
                    pr = project(q, tgt)
                    if pr is None:
                        continue
                    pu, pv, z = pr
                    if not (dist[0] <= z <= dist[1]):
                        continue
                    if not (margin_px <= pu <= CAM_W - margin_px and margin_px <= pv <= CAM_H - margin_px):
                        continue
                    score = math.hypot(pu - CAM_W / 2, pv - CAM_H / 2) / 100.0 + abs(z - 0.22) * 5
                    if best_score is None or score < best_score:
                        best, best_score = q, score
    return best


def ray_floor_hit(T_base_cam, ray_cam, plane_z):
    """Intersect a camera ray (cam frame direction) with the horizontal plane z = plane_z (base)."""
    d = T_base_cam[:3, :3] @ (np.asarray(ray_cam, float) / np.linalg.norm(ray_cam))
    o = T_base_cam[:3, 3]
    if d[2] > -0.1:                       # nearly horizontal ray -> unstable
        return None
    s = (plane_z - o[2]) / d[2]
    if s <= 0:
        return None
    return o + s * d


def camera_footprint(q, plane_z=0.0):
    """Floor points (base frame) seen at the 4 image corners + centre (None where the ray misses)."""
    C = fk(q, 'cam')
    Kinv = np.linalg.inv(CAM_K)
    out = []
    for u, v in [(0, 0), (CAM_W, 0), (CAM_W, CAM_H), (0, CAM_H), (CAM_W / 2, CAM_H / 2)]:
        out.append(ray_floor_hit(C, Kinv @ np.array([u, v, 1.0]), plane_z))
    return out


# ---------------- ROS I/O ----------------
class ArmIO:
    """Servo command / read helpers on an existing (multi-threaded) node."""

    def __init__(self, node, callback_group):
        from rclpy.qos import qos_profile_sensor_data  # noqa: F401
        from ros_robot_controller_msgs.srv import GetBusServoState
        from sensor_msgs.msg import JointState
        from servo_controller_msgs.msg import ServosPosition
        self.node = node
        self._ServosPosition = ServosPosition
        self.pub = node.create_publisher(ServosPosition, '/servo_controller', 1)
        self.get_state = node.create_client(GetBusServoState, '/ros_robot_controller/bus_servo/get_state',
                                            callback_group=callback_group)
        self.q_cmd = None                   # last commanded q (from joint_states or our commands)
        self.joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5']
        node.create_subscription(JointState, '/controller_manager/joint_states', self._js_cb, 1,
                                 callback_group=callback_group)
        self._js = None
        self._js_time = 0.0
        self.lock = threading.Lock()
        self.grip_cmd = None                # last gripper pulse WE commanded (None = unknown)
        self.abort = None                   # threading.Event (Manipulation.abort): cuts the post-move wait

    def _wait(self, t):
        if self.abort is not None:
            self.abort.wait(t)              # returns early on /skill/stop; the caller checks the flag
        else:
            time.sleep(t)

    def _js_cb(self, m):
        d = dict(zip(m.name, m.position))
        if all(n in d for n in self.joint_names):
            # controller_manager publishes rad with the same "flipped" mapping as pulses_to_q
            self._js = np.array([d[n] for n in self.joint_names])
            self._js_time = time.monotonic()

    def joints(self):
        """Current joint angles (rad). /controller_manager/joint_states = last COMMANDED pulses;
        falls back to reading the servos."""
        if self._js is not None and time.monotonic() - self._js_time < 1.0:
            q = self._js.copy()
        else:
            p = self.read_pulses([1, 2, 3, 4, 5])
            if p is None or any(v is None for v in p):
                return None
            q = pulses_to_q(p)
        q[2] += J3_OFFSET                  # commanded / servo angle -> real angle
        return q

    def read_pulses(self, ids, timeout=1.0):
        from ros_robot_controller_msgs.msg import GetBusServoCmd
        from ros_robot_controller_msgs.srv import GetBusServoState
        if not self.get_state.wait_for_service(timeout_sec=timeout):
            return None
        req = GetBusServoState.Request()
        for i in ids:
            c = GetBusServoCmd()
            c.id = int(i)
            c.get_position = 1
            req.cmd.append(c)
        fut = self.get_state.call_async(req)
        ev = threading.Event()
        fut.add_done_callback(lambda _: ev.set())
        if not ev.wait(timeout) or fut.result() is None:
            return None
        res = fut.result()
        out = []
        for s in res.state:
            out.append(int(s.position[0]) if len(s.position) else None)
        return out if len(out) == len(ids) else None

    def gripper_read(self):
        p = self.read_pulses([GRIPPER_ID])
        return None if p is None else p[0]

    def send_pulses(self, pairs, duration):
        """pairs = [(id, pulse)], published to /servo_controller in 'pulse' units."""
        from servo_controller_msgs.msg import ServoPosition
        msg = self._ServosPosition()
        msg.duration = float(duration)
        msg.position_unit = 'pulse'
        for i, p in pairs:
            s = ServoPosition()
            s.id = int(i)
            s.position = float(max(0, min(1000, int(p))))
            msg.position.append(s)
        self.pub.publish(msg)

    def move_q(self, q, duration):
        qs = np.asarray(q, float).copy()
        qs[2] -= J3_OFFSET                 # wanted real angle -> what the servo must be told
        p = q_to_pulses(qs)
        if np.any(p < 0) or np.any(p > 1000):
            raise ValueError(f'pulses out of range: {p.tolist()}')
        with self.lock:
            self.send_pulses([(i + 1, int(v)) for i, v in enumerate(p)], duration)
            self._wait(duration + 0.25)
        self.q_cmd = pulses_to_q(p)
        self.q_cmd[2] += J3_OFFSET

    def gripper(self, pulse, duration=0.8):
        self.grip_cmd = int(pulse)
        with self.lock:
            self.send_pulses([(GRIPPER_ID, pulse)], duration)
            self._wait(duration + 0.3)

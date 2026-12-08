#!/usr/bin/env python3
"""Offline checks for demo_mission/arm.py (no ROS, no robot motion).

Run:  cd ~/ros2_ws/src && PYTHONPATH=demo_mission:manipulation_experiment python3 demo_mission/test/test_arm_geometry.py
"""
import math
import sys

import numpy as np

from demo_mission import arm


def check_fk_against_lab():
    try:
        from manipulation.kinematics import forward_kinematics
    except Exception as e:  # jax missing etc.
        print(f'[skip] lab FK not importable: {e}')
        return
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(30):
        q = rng.uniform(-2.0, 2.0, 5)
        for tgt in ('tcp', 'cam', 'j4'):
            a = np.asarray(forward_kinematics(q.astype(np.float32), tgt), dtype=float)
            b = arm.fk(q, tgt)
            worst = max(worst, np.abs(a - b).max())
    print(f'FK vs lab kinematics.py: max abs diff {worst:.2e}')
    assert worst < 1e-4


def check_pulse_map():
    from manipulation.utils.kinematics_utils import pulse2angle
    p = np.array([500, 750, 0, 375, 500])
    assert np.allclose(pulse2angle(p), arm.pulses_to_q(p))
    assert np.all(arm.q_to_pulses(arm.pulses_to_q(p)) == p)
    print('pulse map == lab pulse2angle: ok')


def check_ik_grid():
    print('\nIK reachability, cube centre z=0.022 (tcp=fingertip), tool down; tilt chosen (deg) or "--":')
    xs = np.arange(0.18, 0.42, 0.02)
    ys = np.arange(-0.24, 0.25, 0.04)
    print('   y\\x ' + ' '.join(f'{x:5.2f}' for x in xs))
    for y in ys:
        row = []
        for x in xs:
            q, t = arm.ik_down(np.array([x, y, 0.022]))
            if q is not None:
                assert np.linalg.norm(arm.fk(q)[:3, 3] - [x, y, 0.022]) < 1e-4
                pre, _ = arm.ik_down(np.array([x, y, 0.022 + 0.06]), tilts=(t,))
                row.append(f'{t:5d}' if pre is not None else '  nP ')
            else:
                row.append('   --')
        print(f'{y:6.2f} ' + ' '.join(row))


def check_named():
    for name, p in arm_poses().items():
        q = arm.pulses_to_q(p)
        P = arm.fk_all(q)
        fp = arm.camera_footprint(q)
        ok, why = arm.collision_free(q)
        print(f'\n{name:10s} pulses {p} tcp {np.round(P["tcp"][:3, 3], 3)} cam {np.round(P["cam"][:3, 3], 3)} '
              f'view dir {np.round(P["cam"][:3, 2], 2)} collision-free={ok} {"" if ok else why}')
        print('   floor footprint (TL, TR, BR, BL, centre):',
              [None if f is None else tuple(np.round(f[:2], 2)) for f in fp])


def arm_poses():
    from demo_mission.skills_impl import LOOK_POSES, DEFAULT_PULSES
    d = {'default': DEFAULT_PULSES}
    d.update(LOOK_POSES)
    return d


def check_camera_look():
    print('\nclose-up look pose (arm.closeup_pose) for cubes on the floor:')
    for x, y in [(0.2, 0.0), (0.25, 0.1), (0.3, -0.15), (0.35, 0.0), (0.22, 0.2)]:
        q = arm.closeup_pose([x, y, 0.03])
        if q is None:
            print(f'  ({x:.2f},{y:.2f}): unreachable')
            continue
        C = arm.fk(q, 'cam')
        ok, why = arm.collision_free(q)
        print(f'  ({x:.2f},{y:.2f}): pulses {arm.q_to_pulses(q).tolist()} cam {np.round(C[:3, 3], 3)} '
              f'free={ok}')


def check_wrist_yaw_with_tilted_tool():
    """The gripper must line up with the cube also when the tool LEANS (every grasp beyond ~22 cm).
    Until 2026-12-08 the wrist turned the wrong way there (20-30 deg off: corner grabs on the robot)."""
    n = 0
    for x, y, z in ((0.26, 0.0, 0.19), (0.30, 0.08, 0.19), (0.25, -0.08, 0.22), (0.33, 0.0, 0.19), (0.28, 0.1, 0.25)):
        for yaw in np.radians([-40, -30, -15, 15, 30, 40]):
            q, tilt = arm.ik_down(np.array([x, y, z]), yaw=yaw)
            if q is None:
                continue
            T = arm.fk(q)
            d = (math.atan2(T[1, 0], T[0, 0]) - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
            assert abs(d) < math.radians(0.1), (x, y, tilt, math.degrees(yaw), math.degrees(d))
            assert abs(q[4]) <= math.radians(46)          # never more than the 45 deg a square needs
            n += tilt > 0
    assert n >= 10                                        # the tilted case is really exercised


def test_wrist_yaw_with_tilted_tool():
    check_wrist_yaw_with_tilted_tool()


def check_wrist_yaw():
    for yaw in np.radians([0, 20, 44, -30, 90]):
        q = arm.ik(np.array([0.25, 0.05, 0.022]), 0.0, yaw=yaw)
        T = arm.fk(q)
        got = math.atan2(T[1, 0], T[0, 0])
        d = (got - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        assert abs(d) < 1e-6, (math.degrees(yaw), math.degrees(got))
    print('wrist yaw alignment (mod 90 deg): ok')


if __name__ == '__main__':
    check_pulse_map()
    check_fk_against_lab()
    check_wrist_yaw()
    check_ik_grid()
    if '--poses' in sys.argv or True:
        try:
            check_named()
        except ImportError as e:
            print('[skip named poses]', e)
    check_camera_look()


def check_scan_paths():
    from demo_mission.skills_impl import LOOK_POSES, DEFAULT_PULSES, SCAN_SEQUENCE
    seq = [DEFAULT_PULSES] + [LOOK_POSES[n] for n in SCAN_SEQUENCE] + [DEFAULT_PULSES]
    for a, b in zip(seq[:-1], seq[1:]):
        ok, why = arm.path_free(arm.pulses_to_q(a), arm.pulses_to_q(b))
        print(f'path {a} -> {b}: {"ok" if ok else why}')


check_scan_paths()

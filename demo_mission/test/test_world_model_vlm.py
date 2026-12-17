"""Unit tests for world_model_node.WorldState and the pure vlm_detector helpers (no ROS graph needed).

  cd ~/ros2_ws/src/demo_mission && PYTHONPATH=. python3 -m pytest -q test/test_world_model_vlm.py
"""
import numpy as np

from demo_mission.vlm_detector import backproject, depth_in_box, parse_detections, to_label
from demo_mission.world_model_node import WorldState


def det(label, x=None, y=None, z=0.015, conf=0.9, zone='zone_1', source='yolo'):
    return {'label': label, 'zone': zone, 'x': x, 'y': y, 'z': z if x is not None else None,
            'conf': conf, 'source': source}


def test_merge_same_cube_weighted_average():
    w = WorldState()
    w.merge(det('cube_red', 1.00, 0.00, conf=0.9))
    w.merge(det('cube_red', 1.03, 0.00, conf=0.3))
    items = w.snapshot()['items']
    assert len(items) == 1
    assert abs(items[0]['x'] - (0.9 * 1.0 + 0.3 * 1.03) / 1.2) < 1e-4
    assert items[0]['n'] == 2 and items[0]['conf'] == 0.9


def test_two_cubes_same_colour_far_apart():
    w = WorldState(unique_cubes=False)   # general mode; the demo uses one cube per colour
    w.merge(det('cube_red', 1.0, 0.0))
    w.merge(det('cube_red', 1.2, 0.0))
    w.merge(det('cube_blue', 1.0, 0.0))
    assert [i['label'] for i in w.snapshot()['items']] == ['cube_red', 'cube_red', 'cube_blue']


def test_moved_object_converges_because_weight_is_capped():
    w = WorldState(merge_dist={'hole': 0.15})
    for _ in range(20):
        w.merge(det('hole', 1.0, 0.0, source='vlm'))
    for _ in range(6):
        w.merge(det('hole', 1.1, 0.0, source='vlm'))
    (it,) = w.snapshot()['items']
    assert it['x'] > 1.07   # 23 % per observation with max_weight 3, conf 0.9


def test_picture_votes_and_zone_map():
    w = WorldState()
    w.merge(det('pic_horse', 2.0, 1.0, conf=0.9, source='vlm'))
    w.merge(det('pic_pony', 2.1, 1.0, conf=0.5, source='vlm'))
    w.merge(det('pic_dog', 0.0, 3.0, conf=0.8, zone='zone_2', source='vlm'))
    s = w.snapshot()
    assert [i['label'] for i in s['items']] == ['pic_horse', 'pic_dog']
    assert s['zones'] == {'zone_1': {'picture': 'horse'}, 'zone_2': {'picture': 'dog'}}
    # two more "pony" votes overturn the name
    w.merge(det('pic_pony', 2.05, 1.0, conf=0.5, source='vlm'))
    w.merge(det('pic_pony', None, conf=0.5, source='vlm'))
    assert w.snapshot()['zones']['zone_1']['picture'] == 'pony'
    assert len(w.snapshot()['items']) == 2


def test_detection_without_xyz():
    w = WorldState()
    w.merge(det('button', None, source='vlm'))
    w.merge(det('button', 0.5, 0.5, source='vlm'))       # same zone -> fills in position
    w.merge(det('button', None, zone='zone_3', source='vlm'))
    items = w.snapshot()['items']
    assert len(items) == 2 and items[0]['x'] == 0.5 and items[0]['n'] == 2


def test_remove_variants_and_rescan():
    w = WorldState(unique_cubes=False)
    w.merge(det('cube_red', 1.0, 0.0))
    w.merge(det('cube_blue', 1.5, 0.0))
    w.merge(det('pic_cat', 1.2, 0.5, source='vlm'))
    w.merge(det('cube_red', 3.0, 0.0, zone='zone_2'))
    assert w.remove('zone_2:cube_red') == 1
    assert w.remove('cube_blue') == 1
    assert w.remove('zone_1') == 2
    s = w.snapshot()
    assert s['items'] == [] and s['zones'] == {'zone_1': {'picture': 'cat'}}   # picture name kept
    w.merge(det('cube_green', 1.0, 0.0))
    assert w.remove(f"id:{w.snapshot()['items'][0]['id']}") == 1
    w.reset()
    assert w.snapshot() == {'items': [], 'zones': {}}


def test_deterministic_output():
    seq = [det('cube_red', 1.0, 0.0), det('pic_cat', 1.2, 0.5), det('cube_red', 1.01, 0.0), det('hole', 2, 2)]
    a, b = WorldState(), WorldState()
    for d in seq:
        a.merge(d)
        b.merge(d)
    sa, sb = a.snapshot(), b.snapshot()
    for s in (sa, sb):
        for it in s['items']:
            it.pop('stamp')
    assert sa == sb


def test_parse_detections_variants():
    raw = '```json\n[{"label":"picture","name":"Horse","box_2d":[100,200,300,400],"confidence":0.9},' \
          '{"label":"hole","box_2d":[500,500,600,700]},{"label":"cube","box_2d":[1,2,3,4]},' \
          '{"label":"button","box_2d":[5,5,1,1]}]\n```'
    d = parse_detections(raw)
    assert [to_label(x) for x in d] == ['pic_horse', 'hole']
    assert parse_detections('[]') == []
    assert parse_detections('{"label":"picture","box_2d":[0,0,10,10]}') == []   # no name -> dropped
    assert parse_detections('[{"label":"picture","name":"paper","box_2d":[0,0,10,10]}]') == []


def test_depth_in_box_and_backprojection():
    depth = np.zeros((360, 640), np.float32)
    depth[100:200, 200:300] = 0.5
    u, v, d, how = depth_in_box(depth, [100 / 360 * 1000, 200 / 640 * 1000, 200 / 360 * 1000, 300 / 640 * 1000])
    assert how == 'box_median' and abs(d - 0.5) < 1e-6 and abs(u - 250) < 1 and abs(v - 150) < 1
    # box over invalid depth -> nearest valid pixel within the search margin
    u, v, d, how = depth_in_box(depth, [100 / 360 * 1000, 320 / 640 * 1000, 200 / 360 * 1000, 360 / 640 * 1000])
    assert how == 'nearest' and abs(d - 0.5) < 1e-6
    _, _, d, how = depth_in_box(np.zeros((360, 640), np.float32), [0, 0, 100, 100])
    assert d is None and how == 'none'
    K = [500.0, 0, 320, 0, 500.0, 180, 0, 0, 1]
    p = backproject(320 + 50, 180 - 25, 1.0, K)
    assert np.allclose(p, [0.1, -0.05, 1.0])


def test_unique_cubes_colour_is_identity_and_stack_height_kept():
    w = WorldState()   # demo default: one cube per colour
    w.merge(det('cube_red', 0.5, 0.5))
    w.merge(det('cube_blue', 1.5, 1.0))
    w.merge(dict(det('cube_blue', 0.5, 0.5), z=0.045, source='place', conf=1.0))   # stacked on red
    w.merge(dict(det('cube_blue', 0.505, 0.5), z=0.015))                           # YOLO, wrong height
    items = {i['label']: i for i in w.snapshot()['items']}
    assert sorted(items) == ['cube_blue', 'cube_red']
    assert items['cube_blue']['placed'] and abs(items['cube_blue']['z'] - 0.045) < 1e-6
    assert abs(items['cube_blue']['x'] - 0.5) < 0.01


def test_place_into_hole_sets_in_hole():
    w = WorldState()
    w.merge(det('hole', 1.0, 1.0))
    w.merge(dict(det('cube_green', 1.01, 1.0), source='place', conf=1.0))
    items = {i['label']: i for i in w.snapshot()['items']}
    assert items['cube_green']['in_hole'] is True


def test_moved_cube_replaces_instead_of_averaging():
    from demo_mission.world_model_node import WorldState
    ws = WorldState(unique_cubes=True)
    for _ in range(3):
        ws.merge({'label': 'cube_green', 'x': 0.0, 'y': 1.30, 'z': 0.18, 'conf': 0.9, 'source': 'yolo'})
    ws.merge({'label': 'cube_green', 'x': 0.03, 'y': 1.24, 'z': 0.18, 'conf': 0.9, 'source': 'yolo'})  # moved 6.7 cm
    it = [v for v in ws.items.values() if v['label'] == 'cube_green']
    assert len(it) == 1 and abs(it[0]['x'] - 0.03) < 1e-9 and abs(it[0]['y'] - 1.24) < 1e-9
    ws.merge({'label': 'cube_green', 'x': 0.04, 'y': 1.24, 'z': 0.18, 'conf': 0.9, 'source': 'yolo'})  # small: average
    assert 0.03 < it[0]['x'] < 0.04


def test_arm_calibration_inverts_a_position_dependent_error():
    import numpy as np
    from demo_mission.skills_impl import Manipulation
    m = Manipulation.__new__(Manipulation)

    def real(c):   # fake arm: overshoots 1.5 cm forward + 5 % further out, drifts left with x
        return np.array([c[0] * 1.05 + 0.015, c[1] + 0.03 * (c[0] - 0.2) + 0.002 * np.sin(20 * c[1])])
    pts = []
    for x in (0.20, 0.27, 0.34):
        for y in (0.10, 0.0, -0.10):
            r = real((x, y))
            pts.append([x, y, float(r[0]), float(r[1])])
    m.calib = {'points': pts}
    m.p = {'calib_residual_weight': 1.0}
    for want in ([0.25, 0.05], [0.30, -0.07], [0.22, 0.0], [0.33, 0.09]):
        got = real(m._calib_cmd(np.array(want)))
        assert np.linalg.norm(got - want) < 0.002, (want, got)


def test_arm_calibration_3d_with_sag():
    import numpy as np
    from demo_mission.skills_impl import Manipulation, PARAMS
    m = Manipulation.__new__(Manipulation)
    m.p = dict(PARAMS, calib_residual_weight=1.0)

    def real(c):   # fake arm: 2.5 cm overshoot, 12 % wider sideways, sags 75 mm/m beyond 0.2 m, -3 mm per level
        return np.array([c[0] + 0.025, c[1] * 1.12, c[2] - 0.075 * (c[0] - 0.2) - 0.1 * (c[2] - 0.2)])
    pts = []
    for lv in (1, 2, 3):
        for x, y in [(0.22, 0.08), (0.22, -0.08), (0.26, 0.0), (0.30, 0.08), (0.30, -0.08)]:
            cmd = np.array([x, y, 0.172 + lv * 0.03 + 0.004])
            r = real(cmd)
            pts.append([*cmd.tolist(), *r.tolist()])
    m.calib = {'points': pts, 'dim': 3}
    for want in ([0.25, 0.05, 0.19], [0.28, -0.06, 0.22], [0.24, 0.0, 0.25]):
        got = real(m._calib_apply(np.array(want)))
        assert np.linalg.norm(got - want) < 0.001, (want, got)


def test_anchor_ignores_amcl_jumps_but_follows_odom():
    import math
    import numpy as np
    from types import SimpleNamespace as NS
    from demo_mission.skills_impl import Manipulation

    def tf(x, y, yaw):
        return NS(transform=NS(translation=NS(x=x, y=y, z=0.0),
                               rotation=NS(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))
    frames = {('map', 'base_footprint'): tf(1.0, 2.0, 0.5), ('odom', 'base_footprint'): tf(0.3, 0.1, 0.2)}
    m = Manipulation.__new__(Manipulation)
    m.tf = NS(lookup_transform=lambda a, b, t: frames[(a, b)])
    m.set_anchor()
    T0 = m.T_map_base()
    frames[('map', 'base_footprint')] = tf(1.3, 1.8, 0.9)          # AMCL jumps, robot did not move
    assert np.allclose(m.T_map_base(), T0)
    frames[('odom', 'base_footprint')] = tf(0.4, 0.1, 0.2)         # robot really moves 10 cm along odom x
    assert abs(np.linalg.norm(m.T_map_base()[:2, 3] - T0[:2, 3]) - 0.10) < 1e-9
    m.clear_anchor()
    assert np.allclose(m.T_map_base()[:2, 3], [1.3, 1.8])          # after goto: live AMCL again


def test_scan_checked_level_overrides_placed_height():
    from demo_mission.world_model_node import WorldState
    ws = WorldState(unique_cubes=True)
    ws.merge({'label': 'cube_green', 'x': 0.15, 'y': 1.52, 'z': 0.217, 'conf': 1.0, 'source': 'place'})   # on red
    it = [v for v in ws.items.values() if v['label'] == 'cube_green'][0]
    ws.merge({'label': 'cube_green', 'x': 0.16, 'y': 1.53, 'z': 0.187, 'conf': 0.9, 'source': 'yolo'})   # plain YOLO
    assert abs(it['z'] - 0.217) < 1e-9                       # placed height kept against unchecked YOLO z
    ws.merge({'label': 'cube_green', 'x': 0.17, 'y': 1.55, 'z': 0.187, 'conf': 0.9, 'source': 'yolo',
              'level_checked': True})                         # moved by hand back onto the desk, 3 cm away
    assert abs(it['z'] - 0.187) < 1e-9 and not it.get('placed')
    ws.merge({'label': 'cube_blue', 'x': 0.30, 'y': 1.40, 'z': 0.217, 'conf': 1.0, 'source': 'place'})
    ws.merge({'label': 'cube_blue', 'x': 0.305, 'y': 1.40, 'z': 0.218, 'conf': 0.9, 'source': 'yolo',
              'level_checked': True})                         # scan agrees: still on the tower
    b = [v for v in ws.items.values() if v['label'] == 'cube_blue'][0]
    assert b['placed'] and abs(b['z'] - 0.217) < 1e-9


def test_red_detection_inside_button_box_is_the_button():
    """YOLO calls the red button a Red_Cube; a red detection inside the VLM button box is dropped (hardware 12-08)."""
    import numpy as np
    from demo_mission import arm
    from demo_mission.skills_impl import LOOK_POSES, Manipulation
    q = arm.pulses_to_q(LOOK_POSES['wide'])
    p_btn, p_cube = [0.30, 0.02, 0.185], [0.30, -0.10, 0.18]
    u, v, _ = arm.project(q, p_btn)
    box = [(v - 25) / arm.CAM_H * 1000, (u - 40) / arm.CAM_W * 1000, (v + 25) / arm.CAM_H * 1000, (u + 40) / arm.CAM_W * 1000]
    cubes = [{'color': 'red', 'p': np.array(p_btn)}, {'color': 'red', 'p': np.array(p_cube)},
             {'color': 'blue', 'p': np.array(p_btn)}]
    hits = Manipulation._button_hits(cubes, [{'label': 'button', 'box_2d': box}, {'label': 'pic_horse'}], q)
    assert len(hits) == 1 and abs(hits[0][1] - 0.02) < 1e-6
    assert Manipulation._button_hits(cubes, None, q) == []


def test_cube_seen_in_two_zones_keeps_the_better_supported_one():
    from demo_mission.world_model_node import WorldState
    wm = WorldState()
    real = {'label': 'cube_green', 'zone': 'zone_2', 'x': 1.81, 'y': 1.38, 'z': 0.18, 'conf': 0.9, 'source': 'yolo', 'hits': 20}
    fake = {'label': 'cube_green', 'zone': 'zone_3', 'x': 0.14, 'y': -1.28, 'z': 0.18, 'conf': 0.55, 'source': 'yolo', 'hits': 4}
    i = wm.merge(real)
    assert wm.merge(fake) == i and wm.items[i]['zone'] == 'zone_2' and abs(wm.items[i]['x'] - 1.81) < 1e-6
    wm2 = WorldState()                       # other order: the real one seen last wins too
    j = wm2.merge(fake)
    wm2.merge(real)
    assert wm2.items[j]['zone'] == 'zone_2' and abs(wm2.items[j]['x'] - 1.81) < 1e-6


def _render_cube(q, centre, yaw, bottom, cs=0.03, bgr=(0, 0, 220)):
    """640x360 image of one cube (all faces one colour) seen from arm pose q."""
    import cv2
    import numpy as np
    from demo_mission import arm
    img = np.full((360, 640, 3), 90, np.uint8)
    c, s = np.cos(yaw), np.sin(yaw)
    cor = [(centre[0] + c * dx - s * dy, centre[1] + s * dx + c * dy)
           for dx, dy in ((-cs / 2, -cs / 2), (cs / 2, -cs / 2), (cs / 2, cs / 2), (-cs / 2, cs / 2))]
    px = lambda p, z: np.array(arm.project(q, [p[0], p[1], z])[:2])  # noqa: E731
    lo, hi = [px(p, bottom) for p in cor], [px(p, bottom + cs) for p in cor]
    for i in range(4):
        j = (i + 1) % 4
        cv2.fillConvexPoly(img, np.array([lo[i], lo[j], hi[j], hi[i]]).astype(np.int32), bgr)
    cv2.fillConvexPoly(img, np.array(hi).astype(np.int32), bgr)
    return img


def test_cube_position_from_colour_blob():
    """Image-only cube position (pick retry / second opinion): within 4 mm on synthetic close-ups."""
    import numpy as np
    from types import SimpleNamespace
    from demo_mission import arm
    from demo_mission import skills_impl as si
    m = object.__new__(si.Manipulation)
    m.p = {'floor_z': 0.172, 'cube_size': 0.03}
    worst = 0.0
    for (x, y, yaw_deg) in ((0.27, 0.0, 0), (0.24, 0.08, 20), (0.30, -0.07, -35), (0.22, -0.02, 44), (0.28, 0.05, -10)):
        q = arm.closeup_pose(np.array([x, y, 0.172 + 0.015]))
        assert q is not None
        img = _render_cube(q, (x, y), np.radians(yaw_deg), 0.172)
        m.io = SimpleNamespace(joints=lambda q=q: q)
        guess = np.array([x + 0.012, y - 0.010, 0.187])          # YOLO is off by 1.5 cm
        p, why = m._cv_top_center(guess, 'red', 1, yaw=np.radians(yaw_deg), frame=img)
        assert p is not None, why
        worst = max(worst, float(np.hypot(p[0] - x, p[1] - y)))
    assert worst < 0.004, worst


def test_hedged_detect_takes_the_first_good_model():
    """Overloaded Gemini models must cost seconds, not a full timeout each (hardware 2026-12-08)."""
    import time
    import pytest
    from demo_mission.vlm_detector import hedged_detect

    def call(jpeg, m):
        if m == 'slow':
            time.sleep(3.0)
            return [], 'slow', 3.0
        if m == 'busy':
            time.sleep(0.2)
            raise RuntimeError('HTTP 503')
        return [{'label': 'button'}], 'ok', 0.1

    t0 = time.time()
    dets, raw, dt, m = hedged_detect(b'', ['busy', 'slow', 'good'], call, stagger=0.5, deadline=5.0)
    assert m == 'good' and dets and time.time() - t0 < 1.5        # busy fails -> slow starts -> 0.5 s -> good
    with pytest.raises(RuntimeError):
        hedged_detect(b'', ['busy', 'busy'], call, stagger=0.2, deadline=2.0)


def test_calibration_drops_a_point_the_others_contradict():
    """2026-12-08 recalibration: one camera measure was 4 cm off and bent the whole map."""
    import numpy as np
    from demo_mission.skills_impl import calib_inliers
    rng = np.random.default_rng(0)
    pts = []
    for z in (0.19, 0.22, 0.25):
        for x, y in ((0.22, 0.08), (0.22, -0.08), (0.26, 0.0), (0.30, 0.08), (0.30, -0.08)):
            real = np.array([x + 0.02 + 0.1 * (x - 0.26), y * 1.05, z]) + rng.normal(0, 0.003, 3)
            pts.append([x, y, z] + real.tolist())
    pts[12][3] -= 0.04                      # the bad one
    keep, dropped = calib_inliers(pts)
    assert [i for i, _ in dropped] == [12] and len(keep) == 14


def _render_box_top(q, hole_xy, hole_yaw, top, size=(0.0335, 0.0345), cube=None):
    """640x360 view of the hole box from arm pose q: light box top with the dark opening, optional cube on it."""
    import cv2
    import numpy as np
    from demo_mission import arm
    img = np.full((360, 640, 3), 60, np.uint8)
    px = lambda x, y, z: np.array(arm.project(q, [x, y, z])[:2])  # noqa: E731
    boxc = [(hole_xy[0] - 0.10, -0.15), (hole_xy[0] + 0.10, -0.15), (hole_xy[0] + 0.10, 0.15), (hole_xy[0] - 0.10, 0.15)]
    cv2.fillConvexPoly(img, np.array([px(x, y, top) for x, y in boxc]).astype(np.int32), (200, 205, 210))
    c, s = np.cos(hole_yaw), np.sin(hole_yaw)
    hc = [(hole_xy[0] + c * dx - s * dy, hole_xy[1] + s * dx + c * dy) for dx, dy in
          ((-size[0] / 2, -size[1] / 2), (size[0] / 2, -size[1] / 2), (size[0] / 2, size[1] / 2), (-size[0] / 2, size[1] / 2))]
    cv2.fillConvexPoly(img, np.array([px(x, y, top) for x, y in hc]).astype(np.int32), (18, 18, 20))
    if cube is not None:
        sub = _render_cube(q, cube[:2], cube[2], top)
        m = (sub != 90).any(axis=2)
        img[m] = sub[m]
    return img


def test_hole_opening_found_on_the_box_top():
    """place_on hole, step 1 and 3: the dark opening (33.5 x 34.5 mm) and the cube beside it are located in
    ONE image to about 1.5 mm, so the shift between them does not depend on the arm's absolute accuracy."""
    import numpy as np
    from types import SimpleNamespace
    from demo_mission import arm
    from demo_mission import skills_impl as si
    m = object.__new__(si.Manipulation)
    m.p = dict(si.PARAMS)
    m.p['floor_z'] = 0.172
    m.p['droop_check'] = False
    m.p['hole_side_gain'] = 1.0      # the mock camera measures exactly (the real one reads distances ~4 % long)
    top = 0.165 + 0.0635
    worst = worst_yaw = worst_rel = 0.0
    for hx, hy, hyaw in ((0.285, 0.0, 0.0), (0.27, 0.02, 4.0), (0.30, -0.025, -5.0), (0.29, 0.01, 2.0)):
        q = arm.closeup_pose(np.array([hx, hy, top]))
        assert q is not None
        m.io = SimpleNamespace(joints=lambda q=q: q)
        cube = (hx + 0.004, hy + 0.055, np.radians(hyaw + 3.0))
        img = _render_box_top(q, (hx, hy), np.radians(hyaw), top, cube=cube)
        hole, why = m._find_hole(np.array([hx + 0.03, hy - 0.02]), top, frame=img)     # prior is 3.6 cm off
        assert hole is not None, why
        c, yaw, size = hole
        worst = max(worst, float(np.hypot(c[0] - hx, c[1] - hy)))
        worst_yaw = max(worst_yaw, abs(np.degrees(yaw) - hyaw))
        assert 0.030 < min(size) and max(size) < 0.039, size
        pc, why = m._cv_top_center(np.array([cube[0] + 0.006, cube[1] - 0.005, top + 0.015]), 'red', 1, yaw=cube[2],
                                   frame=img, top_z=top + 0.03)
        assert pc is not None, why
        rel = (c - pc) - (np.array([hx, hy]) - np.array(cube[:2]))                   # error of the measured SHIFT
        worst_rel = max(worst_rel, float(np.linalg.norm(rel)))
    assert worst < 0.0015 and worst_yaw < 3.0, (worst, worst_yaw)
    assert worst_rel < 0.004, worst_rel


def _hole_mock(arm_err, gain=1.0, hole=(0.287, 0.012, 3.0)):
    """Manipulation with fake motion + synthetic camera frames for _place_in_hole: the 'real' fingertip is at
    gain * commanded + arm_err (m), the cube lands where the real fingertip is, the camera shows the truth."""
    import logging
    import numpy as np
    from types import SimpleNamespace
    from demo_mission import arm
    from demo_mission import skills_impl as si
    m = object.__new__(si.Manipulation)
    m.p = dict(si.PARAMS)
    m.table_height, m.dry_run, m.calib, m.holding = 0.165, False, None, 'red'
    m.floor_off, m.on_box_zone, m.zone_layout, m.zone_surface = 0.007, True, {'zone_3': 'box'}, {'zone_3': 'box'}
    m.p['floor_z'] = 0.172
    m.p['droop_check'] = False
    m.p['hole_side_gain'] = 1.0      # the mock camera measures exactly (the real one reads distances ~4 % long)
    m.log = logging.getLogger('hole_mock')
    top = 0.165 + 0.0635
    st = SimpleNamespace(q=arm.pulses_to_q([500, 765, 15, 220, 500]), cube=None, held=True, grip=550, inside=False,
                         published=[], hole=(hole[0], hole[1], np.radians(hole[2])))

    def real_tip(q):
        T = arm.fk(q)
        return np.array([T[0, 3] * gain + arm_err[0], T[1, 3] * gain + arm_err[1], T[2, 3]]), np.arctan2(T[1, 0], T[0, 0])

    def gripper(pulse, d=0.8):
        tip, yaw = real_tip(st.q)
        closing = pulse >= arm.GRIPPER_CLOSE
        if closing and not st.held and st.cube is not None and np.hypot(*(tip[:2] - st.cube[:2])) < 0.012:
            st.held, st.cube = True, None                         # jaws take (and centre) the cube
        elif not closing and st.held:
            st.held = False
            dx, dy = tip[0] - st.hole[0], tip[1] - st.hole[1]
            c, s = np.cos(-st.hole[2]), np.sin(-st.hole[2])
            hx, hy = c * dx - s * dy, s * dx + c * dy             # in the opening's own axes
            if tip[2] < top + 0.020 and abs(hx) < 0.00175 and abs(hy) < 0.00225:
                st.inside = True                                  # fits: it drops in
            else:
                st.cube = (tip[0], tip[1], yaw)                   # stays on the box top (or on the rim)
        st.grip = pulse
    m._gripper = gripper
    m._move = lambda q, *a, **k: setattr(st, 'q', np.asarray(q, float))
    m._sleep = lambda *a, **k: None
    m.check_abort = lambda: None
    m._gripper_held = lambda: (st.held, 510 if st.held else 540)
    m.arm_default = lambda *a, **k: (True, 'ok')
    m._items = lambda *a, **k: []
    m._publish = lambda dets: st.published.extend(dets)
    m.io = SimpleNamespace(joints=lambda: st.q)
    m._rgb_frame = lambda: _render_box_top(st.q, st.hole[:2], st.hole[2], top, cube=st.cube)
    return m, st


def test_hole_insertion_logic_cancels_the_arm_error():
    """Whole place_on-hole sequence against fake motion: with the arm 7 mm / 5 mm off (far more than the
    1.75 / 2.25 mm slack) the cube must still end INSIDE, because the shift is measured in the image."""
    import numpy as np
    for err in ((0.007, -0.005), (-0.006, 0.004), (0.0, 0.0)):
        m, st = _hole_mock(err)
        ok, msg = m._place_in_hole('zone_3', np.eye(4))
        assert ok and st.inside, (err, msg)
        assert st.published and st.published[0]['in_hole'] is True
    # a cube that ends on the rim must be reported, not called a success (arm gain 12 % off: beyond what one look fixes)
    m, st = _hole_mock((0.004, 0.0), gain=1.12)
    ok, msg = m._place_in_hole('zone_3', np.eye(4))
    assert (ok and st.inside) or ((not ok) and not st.inside), msg


def test_lidar_layout_alone_never_raises_the_support_height():
    """2026-12-10: "no back wall in the lidar scan" was taken for the hole box (there was none), then absolute depth
    heights were (they read 5-8 cm high on the robot: a "box" on all three desks). Only a hole SEEN by Gemini in the
    zone's scan (zone_surface = box) switches a zone to box-top height."""
    from demo_mission import skills_impl as si
    m = object.__new__(si.Manipulation)
    m.p, m.table_height, m.dry_run = dict(si.PARAMS), 0.165, False
    m.floor_off, m.zone_layout, m.zone_surface = 0.007, {'zone_1': 'box'}, {}
    m._set_support('zone_1')
    assert not m.on_box_zone and abs(m.p['floor_z'] - 0.172) < 1e-9
    m.zone_surface['zone_1'] = 'box'
    m._set_support('zone_1')
    assert m.on_box_zone and abs(m.p['floor_z'] - 0.2355) < 1e-9


def test_lidar_housing_is_kept_off_the_desk_edge():
    """2026-12-10: the robot pushed its lidar against a desk until it stopped spinning. A desk edge at lidar height
    disappears from the scan ~11 cm before contact (lidar minimum range), so the last seen gap is carried by odometry."""
    import math
    import time
    import numpy as np
    from types import SimpleNamespace
    from demo_mission import skill_server as ss
    n = object.__new__(ss.SkillServer)
    n.lidar_front, n.lidar_margin, n._lidar_track = 0.13, 0.025, None
    st = SimpleNamespace(x=0.0, edge=0.45)                     # robot x in odom; desk edge at x = 0.45 in odom

    def lookup(target, source, t):
        q = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
        return SimpleNamespace(transform=SimpleNamespace(translation=SimpleNamespace(x=st.x, y=0.0, z=0.0), rotation=q))
    n.tf = SimpleNamespace(lookup_transform=lookup)

    def pts():
        d = st.edge - st.x                                      # edge in the robot frame
        if d < 0.09 + 0.15:                                     # nearer than the lidar's minimum range: invisible
            return np.array([]), np.array([])
        return np.full(9, d), np.linspace(-0.08, 0.08, 9)
    n.scan_points_base = pts
    n.scan_time = time.monotonic()
    assert abs(n.lidar_gap() - (0.45 - 0.13)) < 1e-6           # seen: 32 cm to go
    st.x = 0.20
    n.scan_time = time.monotonic()
    assert abs(n.lidar_gap() - 0.12) < 1e-6                    # still seen at 25 cm
    st.x = 0.28                                                # edge now 17 cm from the centre: invisible
    n.scan_time = time.monotonic()
    g = n.lidar_gap()
    assert abs(g - 0.04) < 1e-6                                # remembered and carried forward by odometry
    st.x = 0.30
    assert n.lidar_gap() < n.lidar_margin                      # 2 cm left: creep / fine dock must stop here
    n._lidar_track = None
    st.x, st.edge = 0.0, 9.0
    n.scan_time = time.monotonic()
    assert math.isinf(n.lidar_gap())                           # nothing at lidar height ahead (lidar passes under the desk)


def test_stack_level_is_inferred_from_several_views():
    """2026-12-10: green stood ON red after a re-stack; the rescan read it at desk level, 10 cm from red, and the
    next pick toppled the stack. The right level is the one where the detections from all look poses agree."""
    import numpy as np
    from demo_mission import arm
    from demo_mission import skills_impl as si
    m = object.__new__(si.Manipulation)
    m.p = dict(si.PARAMS)
    fz, cs = 0.172, 0.03
    m.p['floor_z'] = fz
    rng = np.random.default_rng(0)

    def dets_of(color, xy, level):
        out = []
        top = np.array([xy[0], xy[1], fz + level * cs])
        for name in ('far', 'near', 'near_left', 'near_right'):
            C = arm.fk(arm.pulses_to_q(si.LOOK_POSES[name]), 'cam')
            for _ in range(5):
                ray = np.linalg.inv(C)[:3, :3] @ (top + rng.normal(0, 0.0015, 3) - C[:3, 3])
                alt = {}
                for lv in (1, 2, 3):
                    h = arm.ray_floor_hit(C, ray, fz + lv * cs)
                    alt[lv] = np.array(h[:2])
                out.append({'color': color, 'p': np.array([alt[1][0], alt[1][1], fz + cs / 2]), 'conf': 0.9,
                            'yaw': None, 'level': 1, 'alt': alt, 'hinted': False})
        return out

    dets = dets_of('red', (0.29, 0.03), 1) + dets_of('green', (0.29, 0.03), 2) + dets_of('blue', (0.24, -0.10), 1)
    notes = []
    m._infer_levels(dets, notes)
    g = np.array([d['p'] for d in dets if d['color'] == 'green'])
    assert all(d['level'] == 2 for d in dets if d['color'] == 'green'), notes
    assert np.abs(np.median(g, axis=0) - [0.29, 0.03, fz + 1.5 * cs]).max() < 0.004
    assert all(d['level'] == 1 for d in dets if d['color'] in ('red', 'blue'))      # cubes on the desk stay there
    # two cubes side by side on the desk are NOT read as a stack
    dets = dets_of('red', (0.29, 0.03), 1) + dets_of('green', (0.29, 0.075), 1)
    m._infer_levels(dets, [])
    assert all(d['level'] == 1 for d in dets)


# ---------------- quick exploration: one picture per zone, labels without positions ----------------
def test_glance_parse_and_items():
    from demo_mission.vlm_detector import glance_items, parse_detections
    txt = ('[{"label":"picture","name":"horse","box_2d":[100,300,400,700],"confidence":0.95},'
           '{"label":"cube","name":"red","box_2d":[600,400,680,460],"confidence":0.9},'
           '{"label":"cube","name":"blue","box_2d":[600,500,680,560],"confidence":0.6},'
           '{"label":"cube","name":"yellow","box_2d":[600,500,680,560],"confidence":0.9},'
           '{"label":"hole","name":"","box_2d":[500,300,700,700],"confidence":0.8}]')
    assert not any(d['label'] == 'cube' for d in parse_detections(txt))          # normal looks: cubes stay YOLO's job
    out, notes = glance_items(parse_detections(txt, cubes=True), 'zone_2')
    assert sorted(d['label'] for d in out) == ['cube_red', 'hole', 'pic_horse']  # one cube per desk, no yellow
    assert all(d['x'] is None and d['zone'] == 'zone_2' and d['source'] == 'glance' for d in out)
    assert next(d for d in out if d['label'] == 'cube_red')['on_box'] is True    # the box covers its desk
    assert notes


def test_glance_then_close_scan():
    from demo_mission.world_model_node import WorldState
    w = WorldState()
    for d in ({'label': 'cube_red', 'zone': 'zone_1', 'x': None, 'y': None, 'z': None, 'conf': 0.9, 'source': 'glance'},
              {'label': 'pic_cat', 'zone': 'zone_1', 'x': None, 'y': None, 'z': None, 'conf': 0.9, 'source': 'glance'},
              {'label': 'button', 'zone': 'zone_1', 'x': None, 'y': None, 'z': None, 'conf': 0.9, 'source': 'glance'},
              # a less sure picture of another zone claims red too: the surer one stays
              {'label': 'cube_red', 'zone': 'zone_3', 'x': None, 'y': None, 'z': None, 'conf': 0.6, 'source': 'glance'}):
        w.merge(d)
    snap = w.snapshot()
    red = next(i for i in snap['items'] if i['label'] == 'cube_red')
    assert red['zone'] == 'zone_1' and red['x'] is None and snap['zones']['zone_1']['picture'] == 'cat'
    # the close scan gives the position; no duplicates appear
    w.merge({'label': 'cube_red', 'zone': 'zone_1', 'x': 1.0, 'y': 2.0, 'z': 0.18, 'conf': 0.9, 'source': 'yolo', 'hits': 20})
    w.merge({'label': 'button', 'zone': 'zone_1', 'x': 1.1, 'y': 2.0, 'z': 0.2, 'conf': 0.9, 'source': 'vlm'})
    items = w.snapshot()['items']
    assert len(items) == 3
    red = next(i for i in items if i['label'] == 'cube_red')
    assert (red['x'], red['y'], red.get('hits')) == (1.0, 2.0, 20)
    # a later look from afar never moves a measured cube to another zone
    w.merge({'label': 'cube_red', 'zone': 'zone_2', 'x': None, 'y': None, 'z': None, 'conf': 0.99, 'source': 'glance'})
    assert next(i for i in w.snapshot()['items'] if i['label'] == 'cube_red')['zone'] == 'zone_1'


def test_squeeze_lines_up_on_an_opening_and_gets_through():
    """Doorway 98 cm wide with the 16.5 x 8 cm obstacle in it: from different start offsets / headings the
    measure -> turn -> slide loop of skill_server.squeeze (common.find_opening) ends in the middle of one of the
    two ~41 cm openings, square to it, and the straight drive keeps the 32 x 25 cm body >= 4 cm from everything."""
    import math
    from demo_mission.common import find_opening
    hl, hw = 0.16, 0.125

    def world(ob_y):
        w = [(0.6, y) for y in np.arange(-1.2, -0.49, 0.01)] + [(0.6, y) for y in np.arange(0.49, 1.2, 0.01)]
        w += [(0.56, y) for y in np.arange(ob_y - 0.0825, ob_y + 0.0826, 0.01)]             # obstacle front face
        w += [(x, ob_y - 0.0825) for x in np.arange(0.56, 0.641, 0.01)] + [(x, ob_y + 0.0825) for x in np.arange(0.56, 0.641, 0.01)]
        return np.array(w)

    def seen(W, x, y, th):                     # world points in the robot frame, front 210 deg, >= 15 cm away
        c, s = math.cos(th), math.sin(th)
        d = W - [x, y]
        p = np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]
        r, a = np.hypot(p[:, 0], p[:, 1]), np.degrees(np.arctan2(p[:, 1], p[:, 0]))
        return p[(r > 0.15) & (np.abs(a) < 105)]

    for ob_y in (0.0, 0.03, -0.04):
        W = world(ob_y)
        for y0, th0 in ((0.25, 0.0), (0.33, math.radians(12)), (-0.2, math.radians(-10)), (0.42, math.radians(-8))):
            x, y, th = 0.0, y0, th0
            for _ in range(6):
                op = find_opening(seen(W, x, y, th), hl, hw)
                assert op is not None and op['width'] > 0.36, (ob_y, y0, op)
                if abs(op['turn']) > math.radians(3):
                    th += op['turn']
                elif abs(op['y']) > 0.012:
                    y += math.cos(th) * op['y']
                    x += -math.sin(th) * op['y']
                else:
                    break
            assert abs(th) < math.radians(9), (ob_y, y0, math.degrees(th))   # square to the line between the two edges
            # drive straight; body corners vs every obstacle point
            clear = 9.0
            for d in np.arange(0.0, op['drive'], 0.02):
                cx, cy = x + d * math.cos(th), y + d * math.sin(th)
                c, s = math.cos(th), math.sin(th)
                dd = W - [cx, cy]
                bx, by = c * dd[:, 0] + s * dd[:, 1], -s * dd[:, 0] + c * dd[:, 1]
                ex, ey = np.maximum(np.abs(bx) - hl, 0), np.maximum(np.abs(by) - hw, 0)
                clear = min(clear, float(np.hypot(ex, ey).min()))
            assert clear >= 0.04, (ob_y, y0, math.degrees(th0), clear)
            assert x + op['drive'] * math.cos(th) > 0.6 + hl + 0.05          # the rear ends up past the doorway

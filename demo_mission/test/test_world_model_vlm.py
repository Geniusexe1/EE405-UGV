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


def _desk_depth(q, x_front, table=0.165, K=None):
    """Synthetic 640x360 depth image (mm): desk top at z = table for x >= x_front (|y| < 0.155), floor elsewhere."""
    import numpy as np
    from demo_mission import arm
    C = arm.fk(q, 'cam')
    Kinv = np.linalg.inv(K)
    vv, uu = np.mgrid[0:360, 0:640]
    rays = (C[:3, :3] @ (Kinv @ np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)]))).T
    o = C[:3, 3]
    out = np.zeros(uu.size)
    for plane, on in ((table, True), (0.0, False)):
        t = (plane - o[2]) / np.where(rays[:, 2] < -1e-6, rays[:, 2], np.nan)
        hit = o + rays * t[:, None]
        m = np.isfinite(t) & (out == 0)
        if on:
            m &= (hit[:, 0] >= x_front) & (np.abs(hit[:, 1]) < 0.155) & (hit[:, 0] < x_front + 0.20)
        out[m] = t[m]            # ray length == camera depth only on the axis: use z in the camera frame
        out[m] = (np.linalg.inv(C)[:3, :3] @ (hit[m] - o).T)[2]
    return (out.reshape(360, 640) * 1000).astype(np.uint16)


def test_desk_front_edge_from_depth():
    import numpy as np
    from types import SimpleNamespace
    from demo_mission import arm
    from demo_mission import skills_impl as si
    q = arm.pulses_to_q([500, 765, 15, 220, 500])
    m = object.__new__(si.Manipulation)
    m.table_height, m.p = 0.165, {'depth_min_range': 0.25, 'floor_z': 0.172}
    m._depth_K, m.io = arm.CAM_K, SimpleNamespace(joints=lambda: q)
    orig = si.Manipulation._depth
    try:
        for x_front in (0.32, 0.38, 0.45):
            si.Manipulation._depth = property(lambda self, img=_desk_depth(q, x_front, K=arm.CAM_K): (img, si._now()))
            x, note = m.desk_front_edge()
            assert x is not None and abs(x - x_front) < 0.012, (x_front, x, note)
        # desk already under the camera's lower image border: no edge, no forward move
        si.Manipulation._depth = property(lambda self, img=_desk_depth(q, 0.20, K=arm.CAM_K): (img, si._now()))
        x, note = m.desk_front_edge()
        assert x is None and 'border' in note, (x, note)
    finally:
        si.Manipulation._depth = orig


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

"""Tests for the arena remap / zone recorder helpers in panel_extras (pure parts, no ROS).
Run: cd <scripts dir> && python3 -m pytest tests/test_arena.py -q"""
import os
import struct
import sys
import textwrap
import zlib
from array import array

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import panel_extras as px  # noqa: E402


def test_zone_keys():
    for k in ('1', '2', '3', 'h', '1r', '2r', '3r', 'w'):
        assert px.valid_zone_key(k)
    for k in ('', '4', 'p', 'q', '1R', '1r\n', 'h\nq', None, 1, '11'):
        assert not px.valid_zone_key(k)


def test_key_timeouts():
    assert px.zone_key_timeout('1') == 5.0 and px.zone_key_timeout('h') == 5.0
    assert px.zone_key_timeout('2r') == 10.0 and px.zone_key_timeout('w') == 10.0


def test_map_names():
    assert px.valid_map_name('arena') and px.valid_map_name('run_2-b')
    for n in ('', '../x', 'a b', 'a/b', 'a.b', None, 'ä', 'x' * 65):
        assert not px.valid_map_name(n)


def test_backup_naming(tmp_path):
    (tmp_path / 'arena.pgm').write_bytes(b'x')
    (tmp_path / 'arena.yaml').write_text('a')
    pairs = px.backup_pairs(str(tmp_path), 'arena', '20261217_101500')
    assert [os.path.basename(d) for _, d in pairs] == ['arena.20261217_101500.bak.pgm', 'arena.20261217_101500.bak.yaml']
    assert px.backup_pairs(str(tmp_path), 'new', 'x') == []
    assert len(px.backup_stamp(0)) == 15


def test_part_conflicts():
    assert px.part_conflict('slam', {'nav'}) and px.part_conflict('slam', {'nav', 'yolo'})
    assert px.part_conflict('nav', {'slam'}) and px.part_conflict('all', {'slam'})
    assert px.part_conflict('slam', set()) is None and px.part_conflict('slam', {'slam'}) is None
    assert px.part_conflict('nav', {'mission'}) is None
    assert px.zone_session_conflict(False) and px.zone_session_conflict(True) is None


def test_grid_to_png():
    # 3 wide, 2 high; row 0 is the BOTTOM row: [-1, 0, 100], then top row [50, 0, -1]
    data = array('b', [-1, 0, 100, 50, 0, -1])
    gray = px.grid_gray(data, 3, 2)
    assert gray == bytes([127, 254, 205, 205, 254, 0])        # top row first; 50 -> 127
    png = px.grid_png(data, 3, 2)
    assert png.startswith(b'\x89PNG')
    idat = png[png.index(b'IDAT') + 4:png.index(b'IEND') - 8]
    raw = zlib.decompress(idat)
    assert raw == b'\x00' + gray[:3] + b'\x00' + gray[3:]
    w, h = struct.unpack('>II', png[16:24])
    assert (w, h) == (3, 2)


def test_grid_inputs_and_errors():
    assert px.grid_gray([0, -1], 2, 1) == bytes([254, 205])
    assert px.grid_gray(bytes([255, 100]), 2, 1) == bytes([205, 0])
    with pytest.raises(ValueError):
        px.grid_gray(array('b', [0]), 2, 2)
    with pytest.raises(ValueError):
        px.grid_gray(array('b'), 0, 0)


def test_zone_pose_keeps_alt():
    z = {'x': 1, 'y': 2, 'yaw': 3, 'wall': 0.2, 'alt': {'x': 4, 'y': 5, 'yaw': 6, 'wall': 0.2}}
    assert px.zone_pose(z) == {'x': 1, 'y': 2, 'yaw': 3, 'alt': {'x': 4, 'y': 5, 'yaw': 6}}
    assert px.zone_pose({'x': 1, 'y': 2, 'yaw': 3, 'alt': 'junk'}) == {'x': 1, 'y': 2, 'yaw': 3}


FAKE = textwrap.dedent('''
    import sys
    print("fake recorder up")
    while True:
        k = input("> ").strip()
        if k == "q":
            break
        if k == "h":
            print("saved home: {'x': 1.0}  (hold still...)")
            print("   reference scan: 3 scans -> zone_scans/home.npy")
        elif k == "1r":
            print("!! record the normal layout of zone_1 first")
''')


@pytest.fixture
def session(tmp_path):
    f = tmp_path / 'fake.py'
    f.write_text(FAKE)
    s = px.RecorderSession(argv=[sys.executable, str(f)])
    s.start()
    yield s
    s.stop()


def test_recorder_session_keys(session):
    assert session.wait_idle(5)
    done, lines = session.send('h', timeout=5)
    assert done and lines[0].startswith('saved home') and 'reference scan' in lines[1]
    done, lines = session.send('1r', timeout=5)
    assert done and lines == ['!! record the normal layout of zone_1 first']
    assert any('saved home' in ln for ln in session.lines(50))
    with pytest.raises(ValueError):
        session.send('x')


def test_recorder_stop_and_not_running(session):
    session.stop()
    for _ in range(100):
        if not session.alive():
            break
        import time
        time.sleep(0.1)
    assert not session.alive()
    with pytest.raises(RuntimeError):
        session.send('h')

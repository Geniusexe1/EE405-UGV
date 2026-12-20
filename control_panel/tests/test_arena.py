"""Arena tab routes through the panel server: remap (slam part, live map, map save) and zone recording."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from panel.bridge_client import LONG_TIMEOUTS  # noqa: E402

from test_server import bridge, make  # noqa: E402,F401


def test_map_save_has_a_long_timeout():
    assert LONG_TIMEOUTS['/map/save'] >= 60.0 and LONG_TIMEOUTS['/skill'] >= 240.0


async def test_map_save_waits_longer_than_a_normal_request(make, bridge):
    c = await make(bridge_timeout=0.3)
    bridge.slam_on, bridge.nav_on = True, False
    bridge.delay['/map/save'] = 1.0                               # a normal request would time out after 0.3 s
    r = await c.post('/api/map/save', json={'name': 'arena'})
    assert r.status == 200
    body = await r.json()
    assert body['ok'] and body['files'] == ['arena.pgm', 'arena.yaml'] and len(body['backup']) == 2
    assert ('/map/save', {'name': 'arena'}) in bridge.calls and bridge.map_saved == ['arena']


async def test_map_save_errors_pass_through(make, bridge):
    c = await make()
    r = await c.post('/api/map/save', json={'name': 'arena'})       # mapping is not running
    assert r.status == 409 and 'mapping' in (await r.json())['error']
    bridge.slam_on = True
    r = await c.post('/api/map/save', json={'name': '../x'})
    assert r.status == 400


async def test_remap_rules_and_live_map(make, bridge):
    c = await make()
    r = await c.post('/api/up', json={'what': 'slam'})                # navigation is on
    assert r.status == 409
    assert (await c.post('/api/down', json={'what': 'nav'})).status == 200
    assert (await c.post('/api/up', json={'what': 'slam'})).status == 200
    r = await c.post('/api/up', json={'what': 'nav'})                 # mapping is on
    assert r.status == 409
    r = await c.get('/api/live_map.png')
    assert r.status == 200 and r.headers['Content-Type'] == 'image/png' and (await r.read()).startswith(b'\x89PNG')
    st = await (await c.get('/api/status')).json()
    assert st['running']['slam']['ready'] and not st['running']['nav']['ready']
    assert (await c.post('/api/down', json={'what': 'slam'})).status == 200
    assert (await c.get('/api/live_map.png')).status == 503


async def test_zone_session_and_keys(make, bridge):
    c = await make()
    r = await c.post('/api/zones/record', json={'key': '1'})
    assert r.status == 409                                            # no session yet
    assert (await c.post('/api/zones/session', json={'on': True})).status == 200
    assert (await c.get('/api/zones/session')).status == 200
    r = await c.post('/api/zones/record', json={'key': '2'})
    body = await r.json()
    assert r.status == 200 and body['ok'] and body['lines'][0].startswith('saved zone_2')
    r = await c.post('/api/zones/record', json={'key': 'x'})
    assert r.status == 400
    body = await (await c.post('/api/zones/record', json={'key': '3r'})).json()
    assert body['ok'] is True and 'box layout' in body['lines'][0]
    sess = await (await c.get('/api/zones/session')).json()
    assert sess['on'] and any('saved zone_2' in ln for ln in sess['lines'])
    assert (await c.post('/api/zones/session', json={'on': False})).status == 200
    assert not (await (await c.get('/api/zones/session')).json())['on']


async def test_zone_session_needs_navigation(make, bridge):
    c = await make()
    bridge.nav_on = False
    r = await c.post('/api/zones/session', json={'on': True})
    assert r.status == 409

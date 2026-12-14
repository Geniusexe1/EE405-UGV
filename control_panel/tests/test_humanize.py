import json
import os
import re

import pytest

from panel import humanize as h

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, '..', 'test', 'samples', 'ros_log_sample.txt')


@pytest.mark.parametrize('skill,arg,expected', [
    ('goto', 'zone_2', 'Drive to zone 2'),
    ('goto', 'home', 'Drive back to the start'),
    ('pick', 'blue', 'Pick up the blue cube'),
    ('place_on', 'cube_red', 'Put it on the red cube'),
    ('place_on', 'hole', 'Drop it in the hole'),
    ('place_on', 'next_to:horse', 'Put it next to the horse picture'),
    ('place_on', 'zone_1', 'Put it down in zone 1'),
    ('press_button', '', 'Press the button'),
    ('scan_zone', '', 'Look around the zone'),
])
def test_step_title(skill, arg, expected):
    assert h.step_title(skill, arg) == expected


def test_step_title_unknown_never_raises():
    assert h.step_title('dance', 'wildly') == 'dance wildly'
    assert h.step_title('', '') == ''
    assert h.step_title(None, None) == ''


def _log_lines():
    out = []
    with open(LOG, encoding='utf-8') as f:
        for raw in f:
            m = re.match(r'\[(\w+)\] \[[\d.]+\] \[(\w+)\]: (.*)', raw.rstrip('\n'))
            if m:
                out.append((m.group(1), m.group(2), m.group(3)))
    return out


def test_goto_line():
    text = ('goto(zone_2) -> ok=True (20.5s) reached zone_2 in 20.4s (undock …; '
            'dock: 0.9 cm, -3 deg off; …)')
    r = h.line('mission_manager', text)
    assert r['human'] == 'Reached zone 2 in 20.5 s, parked 0.9 cm off'
    assert r['level'] == 'info'


def test_pick_line_from_sample():
    lines = [t for _, _, t in _log_lines() if t.startswith('pick(green) -> ok=True (12.8s)')]
    assert lines
    r = h.line('mission_manager', lines[0])
    assert r['human'] == 'Picked up green in 12.8 s (lined up 1.2 cm)'
    assert r['level'] == 'info'


def test_failed_place_is_warn():
    lines = [t for _, _, t in _log_lines()
             if t.startswith('place_on(cube_red) -> ok=False') and '3.6 cm' in t]
    assert lines
    r = h.line('mission_manager', lines[0])
    assert r['level'] == 'warn'
    assert r['human'] == 'Stack did not hold: green is 3.6 cm from the red cube'


def test_warn_line_from_sample_is_warn():
    lines = [t for lv, _, t in _log_lines() if lv == 'WARN']
    assert lines
    for t in lines:
        assert h.line('mission_manager', t)['level'] == 'warn'


def test_done_line():
    r = h.line('mission_manager', '[DONE] task complete')
    assert r == {'human': 'Mission complete', 'level': 'info'}


def test_planner_line():
    plan = [{'skill': 'goto', 'arg': 'zone_%d' % (i % 3 + 1)} for i in range(7)]
    text = '[ollama] round 1 attempt 1 (6.1s): ' + json.dumps({'plan': plan})
    r = h.line('llm_planner', text)
    assert r['human'] == 'Planned 7 steps in 6.1 s'
    assert r['level'] == 'info'


def test_planner_line_string_items_truncated():
    text = '[ollama] round 1 attempt 1 (6.1s): {"plan": ["goto zone_2", "pick blue", "goto zone_1", '
    assert h.line('llm_planner', text)['human'] == 'Planned 3 steps in 6.1 s'


def test_unknown_line_passthrough():
    r = h.line('whatever_node', 'xq zz 123 !!')
    assert r == {'human': 'xq zz 123 !!', 'level': 'info'}


def test_every_sample_line_is_safe():
    for lv, src, text in _log_lines():
        r = h.line(src, text)
        assert r['level'] in ('info', 'warn', 'error')
        assert isinstance(r['human'], str) and r['human']


def test_line_garbage_inputs():
    assert h.line(None, None)['level'] == 'info'
    assert h.line('x', '')['human'] == ''


def _mission(state='EXECUTING', step=2, **kw):
    m = {'state': state, 'command': 'stack blue on red', 'step': step, 'n_steps': 3,
         'current': 'goto zone_2',
         'plan': [{'skill': 'pick', 'arg': 'blue'}, 'goto zone_2',
                  {'skill': 'place_on', 'arg': 'cube_red'}],
         'detail': '', 'robot_zone': None, 't': 0}
    m.update(kw)
    return m


def test_steps_executing():
    s = h.steps(_mission())
    assert [x['state'] for x in s] == ['done', 'now', 'next']
    assert [x['n'] for x in s] == [1, 2, 3]
    assert [x['title'] for x in s] == ['Pick up the blue cube', 'Drive to zone 2',
                                       'Put it on the red cube']


def test_steps_done_and_failed_and_idle():
    assert all(x['state'] == 'done' for x in h.steps(_mission('DONE', step=3)))
    f = h.steps(_mission('FAILED', step=3, detail='stack fell'))
    assert [x['state'] for x in f] == ['done', 'done', 'failed']
    assert h.steps(_mission('IDLE', step=0, plan=[])) == []
    assert h.steps(_mission('IDLE')) == []
    assert h.steps({}) == []
    assert h.steps(None) == []


def test_caption():
    head, sub = h.caption(_mission(), 'Going to zone 2.')
    assert head == 'Driving to zone 2 to stack blue on red'
    assert 'Going to zone 2.' in sub
    head, sub = h.caption(_mission(), '')
    assert sub


def test_caption_states():
    assert h.caption(_mission('IDLE', step=0, plan=[], command=''), '') == \
        ('Ready', 'Waiting for a command')
    assert h.caption(_mission('DONE', step=3), '') == ('Mission complete', 'stack blue on red')
    assert h.caption(_mission('FAILED', detail='stack fell'), '') == \
        ('Mission failed', 'stack fell')
    assert h.caption(_mission('FAILED', detail=''), '') == ('Mission failed', 'stack blue on red')
    assert h.caption(None, None) == ('Ready', 'Waiting for a command')


# --- ruling E fixes ---------------------------------------------------------

def test_place_next_to_picture_line():
    r = h.line('mission_manager', 'place_on(next_to:horse) -> ok=True (9.0s) placed green on next_to:horse')
    assert r['human'] == 'Placed green next to the horse picture in 9.0 s'
    assert r['level'] == 'info'


def test_place_in_zone_line():
    r = h.line('mission_manager', 'place_on(zone_1) -> ok=True (9.0s) placed green on zone_1')
    assert r['human'] == 'Put green down in zone 1 in 9.0 s'


def test_place_on_cube_line_unchanged():
    r = h.line('mission_manager', 'place_on(cube_red) -> ok=True (9.0s) placed green on cube_red')
    assert r['human'] == 'Placed green on the red cube in 9.0 s'


def test_caption_keeps_acronyms_and_I():
    head, _ = h.caption(_mission(command='ROS check and then go'), '')
    assert head.endswith('to ROS check and then go')
    head, _ = h.caption(_mission(command='I want blue on red'), '')
    assert head.endswith('to I want blue on red')
    head, _ = h.caption(_mission(command='Stack blue on red'), '')
    assert head.endswith('to stack blue on red')
    head, _ = h.caption(_mission(command='A'), '')
    assert head.endswith('to a')


def test_caption_executing_step_out_of_range_falls_back_to_command():
    for step in (0, 9):
        _, sub = h.caption(_mission(step=step), '')
        assert sub == 'stack blue on red'
    _, sub = h.caption(_mission(step=9, plan=[], n_steps=0, current=''), '')
    assert sub == 'stack blue on red'

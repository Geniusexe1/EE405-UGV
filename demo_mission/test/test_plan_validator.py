"""Offline unit tests for the planner's parse / repair / validate logic (no LLM, no ROS).

  cd ~/ros2_ws/src/demo_mission && python3 -m pytest -q test/test_plan_validator.py
"""
import json
import os

from demo_mission.llm_planner import (Planner, WorldIndex, normalize_and_repair, parse_llm_output,
                                      validate_plan)

WORLD_JSON = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'scripts', 'mock_world.json')))
WORLD = WorldIndex(WORLD_JSON)


def P(*steps):
    return [{'skill': s, 'arg': a} for s, a in steps]


def test_summary():
    s = WORLD.summary()
    assert 'zone_1: picture=horse; cubes=red; hole=yes; button=no' in s
    assert 'zone_2: picture=cat; cubes=blue; hole=no; button=yes' in s


def test_valid_stack():
    plan = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'), ('done', ''))
    assert validate_plan(plan, WORLD, 'zone_3') is None


def test_missing_goto_is_error_and_repaired():
    raw = P(('pick', 'blue'), ('place_on', 'cube_red'), ('done', ''))
    assert 'goto' in validate_plan(raw, WORLD, 'zone_3') or 'zone' in validate_plan(raw, WORLD, 'zone_3')
    fixed, notes = normalize_and_repair(raw, WORLD, 'zone_3')
    assert [s['skill'] for s in fixed] == ['goto', 'pick', 'goto', 'place_on', 'done']
    assert validate_plan(fixed, WORLD, 'zone_3') is None
    assert len(notes) == 2


def test_pick_twice_without_place():
    plan = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('pick', 'red'), ('done', ''))
    assert 'already holds' in validate_plan(plan, WORLD, 'zone_3')


def test_unknown_colour_and_picture():
    assert 'no' in validate_plan(P(('goto', 'zone_1'), ('pick', 'yellow'), ('done', '')), WORLD)
    plan = P(('goto', 'zone_3'), ('pick', 'green'), ('place_on', 'next_to:zebra'), ('done', ''))
    assert 'no picture' in validate_plan(plan, WORLD)


def test_ends_holding_and_missing_done():
    assert 'holding' in validate_plan(P(('goto', 'zone_3'), ('pick', 'green'), ('done', '')), WORLD)
    assert 'done' in validate_plan(P(('goto', 'zone_2'), ('press_button', '')), WORLD)


def test_stacked_cube_cannot_be_picked():
    plan = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'),
             ('pick', 'red'), ('done', ''))
    assert 'stacked' in validate_plan(plan, WORLD)


def test_hole_and_button():
    plan = P(('goto', 'zone_1'), ('pick', 'red'), ('place_on', 'hole'), ('goto', 'zone_2'),
             ('press_button', ''), ('done', ''))
    assert validate_plan(plan, WORLD) is None
    plan = P(('goto', 'zone_1'), ('press_button', ''), ('done', ''))
    assert 'button is in zone_2' in validate_plan(plan, WORLD)


def test_parse_variants_and_normalisation():
    steps, say, feas = parse_llm_output('```json\n{"plan": ["goto(zone 2)", "pick(blue cube)", '
                                        '{"action": "place", "args": ["next to the horses"]}], "say": "ok"}\n```')
    plan, _ = normalize_and_repair(steps, WORLD, None)
    assert plan == P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'next_to:horse'),
                     ('done', ''))
    assert feas and say == 'ok'
    _, _, feas = parse_llm_output('{"plan": [], "say": "no yellow cube", "feasible": false}')
    assert feas is False


class FakeBackend:
    name = 'fake'

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def available(self):
        return True

    def chat(self, msgs):
        self.seen.append(msgs)
        return self.replies.pop(0)


def test_retry_with_error_then_fallback():
    bad = '{"plan": [{"skill": "goto", "arg": "zone_3"}, {"skill": "pick", "arg": "green"}], "say": "x"}'
    good = ('{"plan": [{"skill": "goto", "arg": "zone_3"}, {"skill": "pick", "arg": "green"}, '
            '{"skill": "place_on", "arg": "zone_3"}, {"skill": "done", "arg": ""}], "say": "ok"}')
    b1, b2 = FakeBackend([bad, bad, bad]), FakeBackend([good])
    ok, out = Planner([b1, b2], max_retries=2, log=lambda s: None).plan('pick green and put it down', WORLD_JSON)
    assert ok and out['backend'] == 'fake' and len(b1.seen) == 3 and len(b2.seen) == 1
    assert 'invalid' in b1.seen[1][-1]['content']


def test_infeasible_reported():
    b = FakeBackend(['{"plan": [], "say": "There is no yellow cube.", "feasible": false}'])
    ok, out = Planner([b], log=lambda s: None).plan('pick yellow', {})
    assert not ok and out['error'] == 'infeasible' and 'yellow' in out['say']


def test_wrong_zones_repaired():
    # real qwen2.5:3b output under load: zones swapped
    raw = P(('goto', 'zone_1'), ('pick', 'blue'), ('goto', 'zone_2'), ('place_on', 'cube_red'), ('done', ''))
    fixed, _ = normalize_and_repair(raw, WORLD, 'zone_3')
    assert fixed == P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'), ('done', ''))

"""Offline unit tests for the planner's parse / repair / validate logic (no LLM, no ROS).

  cd ~/ros2_ws/src/demo_mission && python3 -m pytest -q test/test_plan_validator.py
"""
import json
import os

from demo_mission.llm_planner import (Planner, WorldIndex, _sanitize_skill, normalize_and_repair,
                                      parse_llm_output, parse_stack_goals, validate_plan)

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


def test_sanitize_copied_signatures():
    # real qwen2.5:3b output (2026-12-04 bench): signature copied into the skill field
    assert _sanitize_skill('goto(zone): zone_1', 'zone_1') == ('goto', 'zone_1')
    assert _sanitize_skill('pick(color): red', '') == ('pick', 'red')
    assert _sanitize_skill('press_button()', '') == ('press_button', '')
    assert _sanitize_skill('place_on(target): next_to:horse', '') == ('place_on', 'next_to:horse')
    steps, _, _ = parse_llm_output('{"plan": [{"skill": "goto(zone): zone_2", "arg": "zone_2"}, '
                                   '{"skill": "pick(color): blue", "arg": "blue"}]}')
    assert [(s['skill'], s['arg']) for s in steps] == [('goto', 'zone_2'), ('pick', 'blue')]


def test_no_redundant_goto_after_repair():
    # qwen: goto zone_2 before place_on hole (hole is in zone_1, robot already there)
    raw = P(('goto', 'zone_1'), ('pick', 'red'), ('goto', 'zone_2'), ('place_on', 'hole'), ('press_button', ''),
            ('done', ''))
    fixed, _ = normalize_and_repair(raw, WORLD, 'zone_3')
    assert fixed == P(('goto', 'zone_1'), ('pick', 'red'), ('place_on', 'hole'), ('goto', 'zone_2'),
                      ('press_button', ''), ('done', ''))


# ------------------------------------------------------------------ multi-level stacks
STACK_CMDS = {
    'stack blue on red': [['red', 'blue']],
    'Stack blue on red, then place green cube next to the horse': [['red', 'blue']],
    'stack all cubes red then blue then green': [['red', 'blue', 'green']],
    'stack all the cubes': [['*']],
    'make a tower blue green red': [['blue', 'green', 'red']],
    'stack red on blue on green': [['green', 'blue', 'red']],
    'put the red cube on the green one, then press the button': [['green', 'red']],
    'put the red cube in the hole and press the button': [],
    'stack red, blue and green': [['red', 'blue', 'green']],
}

# mock world: red zone_1, blue zone_2, green zone_3 (robot starts in zone_3)
RBG = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'),
        ('goto', 'zone_3'), ('pick', 'green'), ('goto', 'zone_1'), ('place_on', 'cube_blue'), ('done', ''))


def test_parse_stack_goals():
    for cmd, goal in STACK_CMDS.items():
        assert parse_stack_goals(cmd) == goal, cmd


def test_three_level_stack_valid():
    assert validate_plan(RBG, WORLD, 'zone_3', 'stack all cubes red then blue then green') is None
    assert validate_plan(RBG, WORLD, 'zone_3', 'stack green on blue on red') is None
    assert validate_plan(RBG, WORLD, 'zone_3', 'stack all the cubes') is None


def test_three_level_stack_wrong_order_rejected():
    # builds red<green<blue, command wants red<blue<green
    wrong = P(('goto', 'zone_3'), ('pick', 'green'), ('goto', 'zone_1'), ('place_on', 'cube_red'),
              ('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_green'), ('done', ''))
    assert validate_plan(wrong, WORLD, 'zone_3') is None          # physically fine
    err = validate_plan(wrong, WORLD, 'zone_3', 'stack all cubes red then blue then green')
    assert 'Wrong stack' in err and 'pick blue -> place_on cube_red' in err
    # reversed: top named first
    err = validate_plan(RBG, WORLD, 'zone_3', 'make a tower green blue red')
    assert 'Wrong stack' in err


def test_place_on_covered_cube_invalid_top_valid():
    bad = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'),
            ('goto', 'zone_3'), ('pick', 'green'), ('goto', 'zone_1'), ('place_on', 'cube_red'), ('done', ''))
    assert 'already has the blue cube on top' in validate_plan(bad, WORLD, 'zone_3')
    assert validate_plan(RBG, WORLD, 'zone_3') is None              # on the top cube = fine


def test_stack_all_incomplete_rejected():
    two = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'), ('done', ''))
    assert 'ALL cubes' in validate_plan(two, WORLD, 'zone_3', 'stack all the cubes')


def test_stack_missing_colour_needs_infeasible():
    w = WorldIndex({'items': [it for it in WORLD_JSON['items'] if it['label'] != 'cube_green'],
                    'zones': WORLD_JSON['zones']})
    two = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'), ('done', ''))
    assert 'feasible' in validate_plan(two, w, 'zone_3', 'make a tower red blue green')


def _world_with_stack():
    """Blue already placed on red in zone_1 (as skills_impl publishes after place_on cube_red), green in the hole
    variant is tested separately."""
    items = [dict(it) for it in WORLD_JSON['items']]
    red = next(it for it in items if it['label'] == 'cube_red')
    blue = next(it for it in items if it['label'] == 'cube_blue')
    blue.update(zone='zone_1', x=red['x'] + 0.005, y=red['y'] - 0.004, z=red['z'] + 0.031, source='place')
    return {'items': items, 'zones': WORLD_JSON['zones']}


def test_world_stack_in_summary_and_simulation():
    w = WorldIndex(_world_with_stack())
    assert w.on == {'red': 'blue'}
    assert 'zone_1: picture=horse; cubes=red,blue; stack=red<blue (bottom<top); hole=yes' in w.summary()
    # red is under blue: cannot pick; placing green on blue (the top) is fine, on red is not
    assert 'stacked' in validate_plan(P(('goto', 'zone_1'), ('pick', 'red'), ('done', '')), w)
    top = P(('goto', 'zone_3'), ('pick', 'green'), ('goto', 'zone_1'), ('place_on', 'cube_blue'), ('done', ''))
    assert validate_plan(top, w, 'zone_3', 'stack green on blue') is None
    assert validate_plan(top, w, 'zone_3', 'stack all cubes red then blue then green') is None
    under = P(('goto', 'zone_3'), ('pick', 'green'), ('goto', 'zone_1'), ('place_on', 'cube_red'), ('done', ''))
    assert 'already has' in validate_plan(under, w, 'zone_3')


def test_cube_in_hole_not_usable():
    items = [dict(it) for it in WORLD_JSON['items']]
    hole = next(it for it in items if it['label'] == 'hole')
    red = next(it for it in items if it['label'] == 'cube_red')
    red.update(x=hole['x'] + 0.01, y=hole['y'], z=0.0, source='place')
    w = WorldIndex({'items': items, 'zones': WORLD_JSON['zones']})
    assert w.cubes['red'] == [] and w.in_hole == ['red']
    assert 'Already in the hole' in w.summary()


def test_wrong_stack_order_retried():
    wrong = ('{"plan": [{"skill": "goto", "arg": "zone_1"}, {"skill": "pick", "arg": "red"}, '
             '{"skill": "goto", "arg": "zone_2"}, {"skill": "place_on", "arg": "cube_blue"}, '
             '{"skill": "done", "arg": ""}], "say": "x"}')
    good = ('{"plan": [{"skill": "goto", "arg": "zone_2"}, {"skill": "pick", "arg": "blue"}, '
            '{"skill": "goto", "arg": "zone_1"}, {"skill": "place_on", "arg": "cube_red"}, '
            '{"skill": "done", "arg": ""}], "say": "ok"}')
    b = FakeBackend([wrong, good])
    ok, out = Planner([b], max_retries=2, log=lambda s: None).plan('stack blue on red', WORLD_JSON, 'zone_3')
    assert ok and out['attempts'] == 2
    assert 'Wrong stack' in b.seen[1][-1]['content']


def test_pick_covered_cube_needs_unstack_first():
    stack = [('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red')]
    bad = P(*stack, ('pick', 'red'), ('goto', 'zone_3'), ('place_on', 'zone_3'), ('done', ''))
    assert 'blue cube is stacked on the red cube' in validate_plan(bad, WORLD, 'zone_3')
    good = P(*stack, ('pick', 'blue'), ('place_on', 'zone_1'), ('pick', 'red'), ('goto', 'zone_3'),
             ('place_on', 'zone_3'), ('done', ''))
    assert validate_plan(good, WORLD, 'zone_3') is None


def test_stack_then_move_bottom_cube():
    """'stack blue on red then put red next to X': the stack only has to exist at some point (hardware 12-08)."""
    cmd = 'stack blue on red then put red in zone 3'
    plan = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'),
             ('pick', 'blue'), ('place_on', 'zone_1'), ('pick', 'red'), ('goto', 'zone_3'), ('place_on', 'zone_3'),
             ('done', ''))
    assert validate_plan(plan, WORLD, 'zone_3', cmd) is None
    never = P(('goto', 'zone_1'), ('pick', 'red'), ('goto', 'zone_3'), ('place_on', 'zone_3'), ('done', ''))
    assert 'Wrong stack' in validate_plan(never, WORLD, 'zone_3', cmd)


# ---------------- planner robustness (2026-12-08) ----------------
def test_every_worked_example_is_a_valid_plan():
    from demo_mission import planner_examples as pe
    for e in pe.EXAMPLES:
        w = WorldIndex(pe.world_json(e['world']))
        steps = pe.steps_of(e)
        fixed, notes = normalize_and_repair(steps, w, e['robot'])
        assert fixed == steps and not notes, (e['command'], notes)
        assert validate_plan(steps, w, e['robot'], e['command']) is None, e['command']


def test_repair_unstacks_before_picking_a_covered_cube():
    raw = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'),
            ('pick', 'red'), ('goto', 'zone_3'), ('place_on', 'zone_3'), ('done', ''))
    fixed, notes = normalize_and_repair(raw, WORLD, 'zone_3')
    assert [(s['skill'], s['arg']) for s in fixed][4:8] == [('pick', 'blue'), ('place_on', 'zone_1'), ('pick', 'red'),
                                                           ('goto', 'zone_3')]
    assert validate_plan(fixed, WORLD, 'zone_3', 'stack blue on red then put red in zone 3') is None


def test_rules_say_what_is_missing_without_an_llm():
    from demo_mission.llm_planner import missing_things
    assert missing_things('put the yellow cube next to the dog', WORLD) == ['yellow cube']
    assert missing_things('put red next to the zebra', WORLD) == ['zebra picture']
    assert missing_things('stack blue on red then press the red button', WORLD) == []
    ok, res = Planner([]).plan('bring the yellow cube to the horse', WORLD_JSON, 'zone_1')
    assert not ok and res['error'] == 'infeasible' and 'yellow' in res['say']


def test_move_goals_are_checked():
    cmd = 'put the green cube next to the horse and press the button'
    no_press = P(('pick', 'green'), ('goto', 'zone_1'), ('place_on', 'next_to:horse'), ('done', ''))
    assert 'press' in validate_plan(no_press, WORLD, 'zone_3', cmd)
    wrong_zone = P(('pick', 'green'), ('goto', 'zone_2'), ('place_on', 'zone_2'), ('press_button', ''), ('done', ''))
    assert 'next to the horse' in validate_plan(wrong_zone, WORLD, 'zone_3', cmd)
    good = P(('pick', 'green'), ('goto', 'zone_1'), ('place_on', 'next_to:horse'), ('goto', 'zone_2'),
             ('press_button', ''), ('done', ''))
    assert validate_plan(good, WORLD, 'zone_3', cmd) is None
    swap = P(('goto', 'zone_1'), ('pick', 'red'), ('goto', 'zone_2'), ('place_on', 'zone_2'), ('done', ''))
    assert 'where the red cube was' in validate_plan(swap, WORLD, 'zone_3', 'swap the red and blue cube')


class _FakeLLM:
    name = 'fake'

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def available(self):
        return True

    def chat(self, msgs):
        self.calls += 1
        return self.replies.pop(0)


def test_infeasible_reply_is_not_accepted_when_everything_exists():
    good = json.dumps({'plan': [{'skill': 'goto', 'arg': 'zone_2'}, {'skill': 'pick', 'arg': 'blue'},
                                {'skill': 'goto', 'arg': 'zone_1'}, {'skill': 'place_on', 'arg': 'cube_red'},
                                {'skill': 'done', 'arg': ''}], 'say': 'ok', 'feasible': True})
    llm = _FakeLLM(['{"plan": [], "say": "cannot", "feasible": false}', good])
    ok, res = Planner([llm], log=lambda *_: None).plan('stack blue on red', WORLD_JSON, 'zone_3')
    assert ok and llm.calls == 2 and res['plan'][3] == {'skill': 'place_on', 'arg': 'cube_red'}


def test_rules_parse_pronouns_on_top_and_all():
    from demo_mission.llm_planner import parse_actions, rule_plan
    assert parse_actions('bring blue to the dog and stack it on green', WORLD) == [
        ('move', 'blue', 'zone_3', 'next_to:dog'), ('stack', 'blue', 'green')]
    assert parse_actions('stack blue on red, then put green on top', WORLD) == [
        ('stack', 'blue', 'red'), ('stack', 'green', 'blue')]
    assert parse_actions('put all cubes in the hole', WORLD) == [('hole', 'red'), ('hole', 'green'), ('hole', 'blue')]
    assert parse_actions('dance for me', WORLD) is None
    # a plan that forgets one cube of "all cubes" is rejected
    two = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'hole'), ('pick', 'red'),
            ('place_on', 'hole'), ('done', ''))
    assert 'green cube in the hole' in validate_plan(two, WORLD, 'zone_3', 'put all cubes in the hole')
    # and the rules can write the whole plan themselves
    plan, why = rule_plan('swap the red and the blue cube then press the button twice', WORLD, 'zone_3')
    assert plan and [s['skill'] for s in plan].count('press_button') == 2, why


def test_rules_fallback_when_every_llm_attempt_fails():
    llm = _FakeLLM(['nonsense'] * 20)
    ok, res = Planner([llm], log=lambda *_: None).plan('stack all cubes red then blue then green', WORLD_JSON, 'zone_3')
    assert ok and res['backend'] == 'rules'
    assert validate_plan(res['plan'], WORLD, 'zone_3', 'stack all cubes red then blue then green') is None


def test_ontop_spellings_and_no_stacking_on_the_hole_box():
    """Hardware 2026-12-10: 'stack blue ontop of red ontop of green' was read upside down; and a cube in the
    hole zone stands on the 8 cm box, where the arm cannot reach a second level."""
    from demo_mission.llm_planner import parse_stack_goals, rule_plan
    for c in ('stack blue ontop of red ontop of green', 'stack blue on top of red on top of green',
              'stack blue atop red atop green', 'stack blue on-top of red on-top of green'):
        assert parse_stack_goals(c) == [['green', 'red', 'blue']], c
    # red stands on the hole box in zone_1 (as the real scan reports it), blue zone_2, green zone_3
    wj = json.loads(json.dumps(WORLD_JSON))
    for it in wj['items']:
        if it['label'].startswith('cube_'):
            it['on_box'] = it['label'] == 'cube_red'
    world = WorldIndex(wj)
    assert 'ON the hole box' in world.summary()
    on_box = P(('goto', 'zone_2'), ('pick', 'blue'), ('goto', 'zone_1'), ('place_on', 'cube_red'), ('done', ''))
    assert 'hole box' in validate_plan(on_box, world, 'zone_3')
    plan, why = rule_plan('stack blue on red', world, 'zone_3')
    assert plan, why
    seq = [(s['skill'], s['arg']) for s in plan]
    assert seq.index(('pick', 'red')) < seq.index(('pick', 'blue'))          # red is taken off the box first
    assert validate_plan(plan, world, 'zone_3', 'stack blue on red') is None


def test_cubes_named_by_their_place():
    """Hardware 2026-12-10: 'stack cube at cat ontop of cube at apple then press red button' ended as 'press the
    button' only. Mock world: red at the horse (zone_1), blue at the cat (zone_2), green at the dog (zone_3)."""
    from demo_mission.llm_planner import resolve_refs
    assert resolve_refs('stack cube at cat ontop of cube at dog then press red button', WORLD) == \
        'stack blue cube on top of green cube then press red button'
    assert resolve_refs("put the cat's cube on the cube in zone 3", WORLD) == 'put the blue cube on the green cube'
    assert resolve_refs('put the red cube next to the cat', WORLD) == 'put the red cube next to the cat'   # a move, untouched
    ok, res = Planner([], log=lambda *_: None).plan('stack cube at cat ontop of cube at dog then press red button',
                                                    WORLD_JSON, 'zone_3')
    seq = [(s['skill'], s['arg']) for s in res['plan']]
    assert ok and ('place_on', 'cube_green') in seq and ('press_button', '') in seq, seq
    # a plan that only presses the button is NOT enough any more
    only_press = P(('goto', 'zone_2'), ('press_button', ''), ('done', ''))
    assert validate_plan(only_press, WORLD, 'zone_3', resolve_refs('stack cube at cat ontop of cube at dog then press red button', WORLD))
    # a place that has no cube
    wj = json.loads(json.dumps(WORLD_JSON))
    wj['items'] = [it for it in wj['items'] if it['label'] != 'cube_blue']
    ok, res = Planner([], log=lambda *_: None).plan('stack the cube at the cat on the cube at the dog', wj, 'zone_3')
    assert not ok and res['error'] == 'infeasible' and 'cube at the cat' in res['say']


def test_rules_regressions_2026_12_10():
    """Found by the fine-tuning data generator."""
    from demo_mission.llm_planner import Planner, WorldIndex, parse_actions, resolve_refs
    from demo_mission.planner_examples import world_json
    pl = Planner([], log=lambda *_: None)
    # red under blue under green, "stack red on green": the stack bookkeeping looped for ever
    wj = world_json({'zone_1': ('airplane', [], False, False), 'zone_2': ('cow', [], False, False),
                     'zone_3': ('zebra', [['red', 'blue', 'green']], False, False)})
    ok, res = pl.plan('stack red on green, then put blue on top', wj, 'zone_3')
    assert ok and [s['arg'] for s in res['plan'] if s['skill'] == 'place_on'][-2:] == ['cube_green', 'cube_red']
    # "every cube next to X" is all cubes, not "the cube at X"
    wj = world_json({'zone_1': ('cow', [['red'], ['green']], False, False), 'zone_2': ('airplane', [['blue']], False, True),
                     'zone_3': ('bicycle', [], True, False)})
    w = WorldIndex(wj)
    acts = parse_actions(resolve_refs('move every cube next to the airplane', w), w)
    assert sorted(a[1] for a in acts) == ['green', 'red'] and all(a[2] == 'zone_2' for a in acts)
    # greeting, new verbs, "before placing": no clause may be lost
    w = WorldIndex(world_json({'zone_1': ('horse', [['red']], False, True), 'zone_2': ('apple', [['green']], True, False),
                               'zone_3': ('cat', [['blue']], False, False)}))
    assert parse_actions('Hey robot, stack red on green, then put blue on top.', w) == \
        [('stack', 'red', 'green'), ('stack', 'blue', 'red')]
    assert parse_actions('please stack red onto green before placing blue on top', w) == \
        [('stack', 'red', 'green'), ('stack', 'blue', 'red')]
    assert parse_actions('place red atop green, then shift green close to the horse', w) == \
        [('stack', 'red', 'green'), ('move', 'green', 'zone_1', 'next_to:horse')]
    assert parse_actions('could you place red on green and head home?', w) == [('stack', 'red', 'green'), ('home',)]


def test_rules_keep_the_stack_they_build():
    from demo_mission.llm_planner import Planner
    from demo_mission.planner_examples import world_json
    pl = Planner([], log=lambda *_: None)

    def final_on(plan):
        on, held = {}, None
        for s in plan:
            if s['skill'] == 'pick':
                held = s['arg']
                on = {lo: hi for lo, hi in on.items() if hi != held}
            elif s['skill'] == 'place_on' and s['arg'].startswith('cube_'):
                on[s['arg'][5:]] = held
        return on
    # red stands on green; green is needed last: dig it out first, do not dismantle blue-on-red afterwards
    wj = world_json({'zone_1': ('bicycle', [], False, False), 'zone_2': ('cow', [['blue']], False, True),
                     'zone_3': ('horse', [['green', 'red']], False, False)})
    ok, res = pl.plan('stack blue on red, then put green on top', wj, 'zone_2')
    assert ok and final_on(res['plan']) == {'red': 'blue', 'blue': 'green'}
    ok, res = pl.plan('stack blue on red, put green next to the cow and press the button', wj, 'zone_2')
    assert ok and final_on(res['plan']).get('red') == 'blue'
    # the cube picked up from the hole box is no longer "on the box" once it has been stacked
    wj = world_json({'zone_1': ('horse', [['red']], False, False), 'zone_2': ('dog', [['blue']], False, True),
                     'zone_3': ('zebra', [['green']], True, False)})
    for it in wj['items']:
        if it['label'].startswith('cube_'):
            it['on_box'] = it['zone'] == 'zone_3'
    ok, res = pl.plan('stack green on red and afterwards place blue on top', wj, 'zone_1')
    assert ok and final_on(res['plan']) == {'red': 'green', 'green': 'blue'}

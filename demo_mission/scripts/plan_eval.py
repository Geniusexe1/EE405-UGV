#!/usr/bin/env python3
"""Planner exam: many odd commands on several arenas, scored by what the plan actually ACHIEVES
(simulated), not by how it looks. No ROS, no robot.

  PYTHONPATH=~/ros2_ws/src/demo_mission python3 plan_eval.py --backends ollama        # qwen only
  PYTHONPATH=~/ros2_ws/src/demo_mission python3 plan_eval.py --backends gemini
  PYTHONPATH=~/ros2_ws/src/demo_mission python3 plan_eval.py --backends ollama -k swap  # cases containing 'swap'
Options: --examples N (worked examples per prompt, default 3), --rounds N, -v (print plans)
Add cases to CASES; add worked examples for the LLM to demo_mission/planner_examples.py.
"""
import argparse
import json
import time

from demo_mission.llm_planner import COLORS, Planner, WorldIndex, make_backends
from demo_mission.planner_examples import world_json

# zone -> (picture, stacks bottom..top, hole, button)
W = {
    'today': {'zone_1': ('horse', [['blue']], False, True), 'zone_2': ('apple', [['green']], False, False),
              'zone_3': ('cat', [['red']], True, False)},
    'stacked': {'zone_1': ('horse', [], False, True), 'zone_2': ('apple', [['red', 'blue']], False, False),
                'zone_3': ('cat', [['green']], True, False)},
    'tower': {'zone_1': ('dog', [['green', 'red', 'blue']], False, False), 'zone_2': ('zebra', [], True, False),
              'zone_3': ('bird', [], False, True)},
    'pair': {'zone_1': ('cow', [['red'], ['green']], False, False), 'zone_2': ('airplane', [['blue']], False, True),
             'zone_3': ('bicycle', [], True, False)},
}


def run_plan(plan, world):
    """Final state of a (validated) plan: where each cube is, stacks, button presses, stacks seen on the way."""
    zone = {c: (z[0] if z else None) for c, z in world.cubes.items()}
    on, seen, cur, holding, pressed = dict(world.on), [dict(world.on)], None, None, 0
    for s in plan:
        k, a = s['skill'], s['arg']
        if k == 'goto':
            cur = a
        elif k == 'pick':
            holding = a
            on = {b: t for b, t in on.items() if t != a}
        elif k == 'place_on':
            zone[holding] = 'hole' if a == 'hole' else cur
            if a.startswith('cube_'):
                on[a[5:]] = holding
            holding = None
        elif k == 'press_button':
            pressed += 1
        seen.append(dict(on))
    return {'zone': zone, 'on': on, 'pressed': pressed, 'seen': seen, 'at': cur}


INF = 'infeasible'
CASES = [
    # (world, robot zone, command, check(final state) or INF)
    ('today', 'zone_3', 'stack blue on red', lambda s: s['on'] == {'red': 'blue'}),
    ('today', 'zone_3', 'stack blue on red then put red next to apple then press the red button',
     lambda s: s['zone']['red'] == 'zone_2' and s['pressed'] >= 1 and any(o.get('red') == 'blue' for o in s['seen'])),
    ('today', 'zone_1', 'put the green cube next to the horse', lambda s: s['zone']['green'] == 'zone_1'),
    ('today', 'zone_2', 'put green in the hole and press the button',
     lambda s: s['zone']['green'] == 'hole' and s['pressed'] >= 1),
    ('today', 'zone_1', 'stack all cubes red then blue then green', lambda s: s['on'] == {'red': 'blue', 'blue': 'green'}),
    ('today', 'zone_3', 'swap the blue and the green cube',
     lambda s: s['zone']['blue'] == 'zone_2' and s['zone']['green'] == 'zone_1'),
    ('today', 'zone_3', 'replace the red and blue cube',
     lambda s: s['zone']['red'] == 'zone_1' and s['zone']['blue'] == 'zone_3'),
    ('today', 'zone_3', 'pick up the yellow cube and bring it to the horse', INF),
    ('today', 'zone_3', 'put red next to the zebra', INF),
    ('today', 'zone_2', 'first press the button, then bring blue to the cat and stack it on red',
     lambda s: s['pressed'] >= 1 and s['on'].get('red') == 'blue'),
    ('today', 'zone_2', 'put the red cube on the green cube, then move green next to the horse',
     lambda s: s['zone']['green'] == 'zone_1' and any(o.get('green') == 'red' for o in s['seen'])),
    ('stacked', 'zone_3', 'move the red cube next to the cat', lambda s: s['zone']['red'] == 'zone_3'),
    ('stacked', 'zone_1', 'put blue in the hole', lambda s: s['zone']['blue'] == 'hole'),
    ('stacked', 'zone_2', 'put red on blue', lambda s: s['on'] == {'blue': 'red'}),
    ('stacked', 'zone_3', 'press the button then stack green on blue',
     lambda s: s['pressed'] >= 1 and s['on'].get('blue') == 'green'),
    ('stacked', 'zone_3', 'put the red cube in the hole', lambda s: s['zone']['red'] == 'hole'),
    ('tower', 'zone_2', 'take the tower apart', lambda s: s['on'] == {}),
    ('tower', 'zone_1', 'put the green cube in the hole', lambda s: s['zone']['green'] == 'hole'),
    ('tower', 'zone_3', 'bring the red cube to zone 3 and press the button',
     lambda s: s['zone']['red'] == 'zone_3' and s['pressed'] >= 1),
    ('tower', 'zone_1', 'make a tower blue red green', lambda s: s['on'] == {'blue': 'red', 'red': 'green'}),
    ('pair', 'zone_3', 'stack green on red, then put blue on top', lambda s: s['on'] == {'red': 'green', 'green': 'blue'}),
    ('pair', 'zone_1', 'put all cubes in the hole', lambda s: all(s['zone'][c] == 'hole' for c in COLORS)),
    ('pair', 'zone_2', 'move every cube next to the airplane', lambda s: all(s['zone'][c] == 'zone_2' for c in COLORS)),
    ('pair', 'zone_1', 'press the button twice', lambda s: s['pressed'] >= 2),
    ('pair', 'zone_3', 'put red next to the bicycle and green next to the airplane, then press the button',
     lambda s: s['zone']['red'] == 'zone_3' and s['zone']['green'] == 'zone_2' and s['pressed'] >= 1),
    ('pair', 'zone_2', 'bring the blue cube to the cow, put it on the green one and go home',
     lambda s: s['on'].get('green') == 'blue' and s['at'] == 'home'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backends', default='ollama')
    ap.add_argument('--examples', type=int, default=3)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('-k', default='', help='only cases whose command contains this text')
    ap.add_argument('-v', action='store_true')
    ap.add_argument('--model', default='qwen2.5:3b', help='ollama model, e.g. qwen3:4b-instruct or team5-planner')
    ap.add_argument('--style', default='full', choices=['full', 'compact'],
                    help='compact = short prompt for the fine-tuned model')
    ap.add_argument('--no-rules', action='store_true', help='score the LLM alone (no rescue by the command rules)')
    a = ap.parse_args()
    logs = []
    pl = Planner(make_backends(a.backends.split(','), ollama_model=a.model, ollama_prompt_style=a.style),
                 log=logs.append, rounds=a.rounds, n_examples=a.examples, rules_fallback=not a.no_rules)
    rows, t_all = [], time.time()
    for wk, rz, cmd, check in CASES:
        if a.k and a.k not in cmd:
            continue
        del logs[:]
        wj = world_json(W[wk])
        t0 = time.time()
        ok, res = pl.plan(cmd, wj, rz)
        dt = time.time() - t0
        if check == INF:
            good = (not ok) and res.get('error') == 'infeasible'
        else:
            good = bool(ok) and bool(check(run_plan(res['plan'], WorldIndex(wj))))
        calls = sum(1 for l in logs if ' attempt ' in l)
        rows.append((good, wk, cmd, dt, calls, res))
        print(f'{"PASS" if good else "FAIL"} {dt:5.1f}s {calls} call(s) by {res.get("backend", "-"):6s} [{wk}] {cmd}', flush=True)
        if a.v or not good:
            print('      ' + (' -> '.join(f'{s["skill"]}({s["arg"]})' for s in res['plan']) or res.get('error', '')[:300]))
            if res.get('notes'):
                print('      repaired: ' + '; '.join(res['notes']))
    n = len(rows)
    first = sum(1 for r in rows if r[0] and r[4] <= 1)
    by_rules = sum(1 for r in rows if r[0] and r[5].get('backend') == 'rules' and r[4] > 0)
    print(f'\n{sum(r[0] for r in rows)}/{n} passed ({first} on the first LLM call, {by_rules} rescued by the rules), '
          f'mean {sum(r[3] for r in rows) / max(n, 1):.1f}s, max {max(r[3] for r in rows):.1f}s, '
          f'total {time.time() - t_all:.0f}s  [{a.backends} {a.model} {a.style}, {a.examples} examples, {a.rounds} rounds]')


if __name__ == '__main__':
    main()

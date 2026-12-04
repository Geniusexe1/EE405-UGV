#!/usr/bin/env python3
"""Offline planner test (no ROS, no robot): runs demo_mission.llm_planner.Planner on test commands.

  PYTHONPATH=~/ros2_ws/src/demo_mission python3 plan_cli.py                       # all test commands, ollama then gemini
  PYTHONPATH=~/ros2_ws/src/demo_mission python3 plan_cli.py --backends gemini
  PYTHONPATH=~/ros2_ws/src/demo_mission python3 plan_cli.py --backends ollama "stack blue on red"
Options: --world <json file> (default mock_world.json next to this script), --robot-zone zone_3, -q (quiet)
"""
import argparse
import json
import os
import sys
import time

from demo_mission.llm_planner import Planner, make_backends

HERE = os.path.dirname(os.path.abspath(__file__))
COMMANDS = [
    'stack blue on red',
    'Stack blue on red, then place green cube next to the horse',
    'put the red cube in the hole and press the button',
    'put the yellow cube next to the dog',
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('commands', nargs='*', default=COMMANDS)
    ap.add_argument('--backends', default='ollama,gemini')
    ap.add_argument('--world', default=os.path.join(HERE, 'mock_world.json'))
    ap.add_argument('--robot-zone', default='zone_3')
    ap.add_argument('--ollama-model', default='qwen2.5:3b')
    ap.add_argument('--gemini-model', default='gemini-3.5-flash-lite')
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--ollama-timeout', type=float, default=90)
    ap.add_argument('-q', '--quiet', action='store_true')
    a = ap.parse_args()
    world = json.load(open(a.world))
    planner = Planner(make_backends(a.backends.split(','), ollama_model=a.ollama_model,
                                    ollama_timeout=a.ollama_timeout, gemini_model=a.gemini_model),
                      max_retries=a.retries, log=(lambda s: None) if a.quiet else (lambda s: print('   ', s)))
    for cmd in a.commands:
        t = time.time()
        ok, out = planner.plan(cmd, world, a.robot_zone)
        steps = ' -> '.join(f"{s['skill']}({s['arg']})" if s['arg'] else s['skill'] for s in out['plan'])
        print(f'\n== {cmd!r}  [{time.time() - t:.1f}s ok={ok} backend={out.get("backend")} '
              f'attempts={out.get("attempts")}]\n   plan: {steps or "-"}\n   say: {out["say"]}')
        if out.get('notes'):
            print(f'   repairs: {out["notes"]}')
        if out.get('error'):
            print(f'   error: {out["error"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

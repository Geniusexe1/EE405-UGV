#!/usr/bin/env python3
"""LLM planner (owner: Member C).

Turns (command, world model) into a validated list of skill calls.

Interfaces (frozen, see NODE_MAP.md):
  srv  /llm_planner/plan  interfaces/srv/SetString
       data    = JSON {"command": "...", "world": <world model JSON (dict or string)>,
                       "robot_zone": "zone_3"}          # robot_zone optional (where the robot is now)
       message = JSON {"plan": [{"skill": "goto", "arg": "zone_2"}, {"skill": "pick", "arg": "red"}, ...],
                       "say": "short sentence for the user", "backend": "ollama", "notes": [...]}
       success = False  -> message JSON {"plan": [], "say": "<reason to speak>", "error": "..."}
                           (error == "infeasible" when the command cannot be done with this world)

Backends (param `backends`, tried in order): "ollama" (local qwen2.5:3b) then "gemini" (Flash only).
Every backend answer is normalised + repaired (missing goto inserted, `done` appended), then validated
by simulating the plan against the world model. Invalid -> the error goes back to the same backend
(max `max_retries` retries), then the next backend, then a clear failure.

The core (`Planner`, `normalize_and_repair`, `validate_plan`, `WorldIndex`) has no ROS dependency,
so it can be tested offline: see demo_mission/scripts/plan_cli.py and demo_mission/test/.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

ZONES = ['zone_1', 'zone_2', 'zone_3']
GOTO_TARGETS = ZONES + ['home']
COLORS = ['red', 'green', 'blue']
SKILLS = ['goto', 'scan_zone', 'pick', 'place_on', 'press_button', 'say', 'done']
ACTING = {'pick', 'place_on', 'press_button'}


# =============================== world model ===============================
def _norm_pic(name):
    n = str(name).strip().lower()
    for _ in range(2):
        n = re.sub(r'^(next_to:|pic_|picture_|the |a |an |the_)', '', n)
    return re.sub(r'[\s\-]+', '_', n.strip(' ."\''))


class WorldIndex:
    """Which zone holds which cube / hole / button / picture."""

    def __init__(self, world):
        if isinstance(world, str):
            world = json.loads(world) if world.strip() else {}
        world = world or {}
        self.cubes = {c: [] for c in COLORS}      # colour -> list of zones (duplicates allowed)
        self.holes, self.buttons = set(), set()
        self.pics = {}                            # picture name -> set(zones)
        for it in world.get('items', []) or []:
            label, zone = str(it.get('label', '')).lower(), it.get('zone')
            if zone not in ZONES:
                continue
            if label.startswith('cube_') and label[5:] in self.cubes:
                self.cubes[label[5:]].append(zone)
            elif label == 'hole':
                self.holes.add(zone)
            elif label == 'button':
                self.buttons.add(zone)
            elif label.startswith('pic_'):
                self.pics.setdefault(_norm_pic(label), set()).add(zone)
        for zone, info in (world.get('zones') or {}).items():
            pic = (info or {}).get('picture')
            if zone in ZONES and pic:
                self.pics.setdefault(_norm_pic(pic), set()).add(zone)

    def match_pic(self, name):
        """Exact or loose (plural/substring) match to a known picture name, else None."""
        n = _norm_pic(name)
        if n in self.pics:
            return n
        cands = [p for p in self.pics if p.rstrip('s') == n.rstrip('s') or p in n or n in p]
        return cands[0] if len(cands) == 1 else None

    def summary(self):
        lines = []
        for z in ZONES:
            pics = sorted(p for p, zs in self.pics.items() if z in zs)
            cubes = [c for c in COLORS for zz in self.cubes[c] if zz == z]
            lines.append(f'{z}: picture={",".join(pics) or "none"}; '
                         f'cubes={",".join(cubes) or "none"}; '
                         f'hole={"yes" if z in self.holes else "no"}; '
                         f'button={"yes" if z in self.buttons else "no"}')
        missing = [c for c in COLORS if not self.cubes[c]]
        if missing:
            lines.append(f'NOT in the arena (cannot be used): {", ".join(c + " cube" for c in missing)}')
        if not self.holes:
            lines.append('There is NO hole.')
        if not self.buttons:
            lines.append('There is NO button.')
        return '\n'.join(lines)


# =============================== parsing ===============================
def _extract_json(text):
    text = (text or '').strip()
    text = re.sub(r'^```(?:json)?|```$', '', text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def parse_llm_output(text):
    """LLM text -> (steps, say, feasible). Accepts {"plan":[{"skill","arg"}]} and a few common variants
    (lists of strings like "pick(blue)", {"action":..}, {"skill":"pick","args":["blue"]})."""
    obj = _extract_json(text)
    if isinstance(obj, list):
        obj = {'plan': obj}
    raw = obj.get('plan', obj.get('steps', obj.get('actions', []))) or []
    steps = []
    for s in raw:
        if isinstance(s, str):
            m = re.match(r'\s*([a-z_ ]+?)\s*(?:\((.*)\))?\s*$', s.strip(), re.I)
            if not m:
                raise ValueError(f'cannot parse step {s!r}')
            skill, arg = m.group(1), (m.group(2) or '')
        elif isinstance(s, dict):
            skill = s.get('skill', s.get('action', s.get('name', '')))
            arg = s.get('arg', s.get('args', s.get('argument', s.get('target', ''))))
            if isinstance(arg, list):
                arg = arg[0] if arg else ''
            if isinstance(arg, dict):
                arg = next(iter(arg.values()), '')
        else:
            raise ValueError(f'cannot parse step {s!r}')
        steps.append({'skill': str(skill).strip().lower(),
                      'arg': '' if arg is None else str(arg).strip().strip('\'"')})
    feasible = obj.get('feasible', True)
    if isinstance(feasible, str):
        feasible = feasible.lower() not in ('false', 'no', '0')
    return steps, str(obj.get('say', '') or ''), bool(feasible)


def _norm_arg(skill, arg, world):
    a = arg.strip()
    al = a.lower()
    if skill == 'goto':
        if 'home' in al:
            return 'home'
        m = re.search(r'(\d)', al)
        return f'zone_{m.group(1)}' if m else al
    if skill == 'pick':
        al = re.sub(r'^(cube_|the )', '', al)
        return re.sub(r'[_\s]*cube$', '', al)
    if skill == 'place_on':
        al = re.sub(r'\s+', '_', al)
        if al.startswith('next_to') or al.startswith('beside'):
            name = re.sub(r'^(next_to[:_]?|beside[:_]?)', '', al)
            pic = world.match_pic(name)
            return f'next_to:{pic or _norm_pic(name)}'
        if al in COLORS:
            return f'cube_{al}'
        m = re.match(r'^(?:the_)?(red|green|blue)_cube$', al)
        if m:
            return f'cube_{m.group(1)}'
        if 'hole' in al:
            return 'hole'
        m = re.match(r'^zone_?(\d)$', al)
        if m:
            return f'zone_{m.group(1)}'
        return al
    if skill in ('scan_zone', 'press_button', 'done'):
        return ''
    return a   # say


# =============================== repair + validate ===============================
def _target_zones(skill, arg, world, cube_zones):
    """Zones where `skill(arg)` can be executed (None = not applicable)."""
    if skill == 'pick':
        return set(cube_zones.get(arg, []))
    if skill == 'press_button':
        return set(world.buttons)
    if skill == 'place_on':
        if arg.startswith('cube_'):
            return set(cube_zones.get(arg[5:], []))
        if arg == 'hole':
            return set(world.holes)
        if arg.startswith('next_to:'):
            return set(world.pics.get(arg[8:], set()))
        if arg in ZONES:
            return {arg}
    return None


_SKILL_ALIASES = {'place': 'place_on', 'go_to': 'goto', 'move_to': 'goto', 'press': 'press_button',
                  'scan': 'scan_zone', 'navigate': 'goto', 'grab': 'pick', 'speak': 'say', 'drop': 'place_on'}


def normalize_and_repair(steps, world, robot_zone=None):
    """Normalise skill names/args; insert a goto before acting in another zone; drop duplicate gotos;
    cut everything after done and append done. Returns (steps, notes)."""
    notes, out = [], []
    cur = robot_zone if robot_zone in GOTO_TARGETS else None
    cube_zones = {c: list(z) for c, z in world.cubes.items()}
    holding = None
    for s in steps:
        skill = s['skill'].replace(' ', '_')
        skill = _SKILL_ALIASES.get(skill, skill)
        arg = _norm_arg(skill, s.get('arg', ''), world)
        if skill == 'done':
            break
        if skill == 'goto':
            if cur == arg:
                notes.append(f'dropped redundant goto {arg}')
                continue
            cur = arg
        elif skill in ACTING:
            zones = _target_zones(skill, arg, world, cube_zones)
            if zones and cur not in zones:
                z = sorted(zones)[0]
                notes.append(f'inserted goto {z} before {skill}({arg})')
                out.append({'skill': 'goto', 'arg': z})
                cur = z
            # cube bookkeeping so later gotos are inserted correctly
            if skill == 'pick' and arg in cube_zones and cur in cube_zones[arg]:
                cube_zones[arg].remove(cur)
                holding = arg
            elif skill == 'place_on' and holding:
                if arg != 'hole':
                    cube_zones[holding].append(cur)
                holding = None
        out.append({'skill': skill, 'arg': arg})
    out.append({'skill': 'done', 'arg': ''})
    # a goto directly followed by another goto is useless: keep only the last one
    kept = []
    for s in out:
        if kept and s['skill'] == 'goto' and kept[-1]['skill'] == 'goto':
            notes.append(f'dropped useless goto {kept[-1]["arg"]}')
            kept.pop()
        kept.append(s)
    return kept, notes


def validate_plan(plan, world, robot_zone=None):
    """Simulate the plan against the world. Returns an error message, or None if valid."""
    if not plan or all(s['skill'] in ('done', 'say') for s in plan):
        return 'The plan has no actions.'
    cur = robot_zone if robot_zone in GOTO_TARGETS else None
    cube_zones = {c: list(z) for c, z in world.cubes.items()}
    covered = {}          # colour -> colour stacked on top of it
    holding = None
    for i, s in enumerate(plan):
        skill, arg = s['skill'], s['arg']
        tag = f'Step {i + 1} {skill}("{arg}")'
        if skill not in SKILLS:
            return f'{tag}: unknown skill. Allowed skills: {", ".join(SKILLS)}.'
        if skill == 'done':
            if i != len(plan) - 1:
                return f'{tag}: done must be the last step.'
            continue
        if skill in ACTING and cur not in ZONES:
            return f'{tag}: the robot is not in a zone. Add goto(zone_N) first.'
        if skill == 'goto':
            if arg not in GOTO_TARGETS:
                return f'{tag}: arg must be one of {GOTO_TARGETS}.'
            cur = arg
        elif skill == 'pick':
            if arg not in COLORS:
                return (f'{tag}: there is no {arg} cube; arg must be red, green or blue. If the command needs '
                        f'a cube that is not in WORLD, reply with an empty plan and "feasible": false.')
            if not world.cubes[arg]:
                return (f'{tag}: there is no {arg} cube in the arena. If the command needs it, reply with an '
                        f'empty plan and "feasible": false.')
            if not cube_zones[arg]:
                return f'{tag}: the {arg} cube is already in the gripper or in the hole.'
            if holding:
                return f'{tag}: the gripper already holds the {holding} cube. place_on it first.'
            if cur not in cube_zones[arg]:
                return (f'{tag}: the {arg} cube is in {cube_zones[arg][0]}, but the robot is in {cur}. '
                        f'goto {cube_zones[arg][0]} first.')
            if covered.get(arg):
                return f'{tag}: the {covered[arg]} cube is stacked on the {arg} cube.'
            cube_zones[arg].remove(cur)
            for k, v in list(covered.items()):
                if v == arg:
                    del covered[k]
            holding = arg
        elif skill == 'place_on':
            if not holding:
                return f'{tag}: the gripper is empty. pick a cube first.'
            if arg.startswith('cube_'):
                c = arg[5:]
                if c not in COLORS:
                    return f'{tag}: unknown cube colour.'
                if c == holding:
                    return f'{tag}: cannot place the {c} cube on itself.'
                if not cube_zones[c]:
                    return f'{tag}: there is no {c} cube to stack on.'
                if cur not in cube_zones[c]:
                    return f'{tag}: the {c} cube is in {cube_zones[c][0]}, but the robot is in {cur}.'
                if covered.get(c):
                    return f'{tag}: the {c} cube already has the {covered[c]} cube on top.'
                covered[c] = holding
            elif arg == 'hole':
                if cur not in world.holes:
                    return f'{tag}: there is no hole in {cur}.' + \
                        (f' The hole is in {sorted(world.holes)[0]}.' if world.holes else ' There is no hole at all.')
            elif arg.startswith('next_to:'):
                pic = arg[8:]
                if pic not in world.pics:
                    return f'{tag}: there is no picture "{pic}". Known pictures: {sorted(world.pics) or "none"}.'
                if cur not in world.pics[pic]:
                    return f'{tag}: the {pic} picture is in {sorted(world.pics[pic])[0]}, but the robot is in {cur}.'
            elif arg in ZONES:
                if cur != arg:
                    return f'{tag}: the robot is in {cur}; goto {arg} first.'
            else:
                return f'{tag}: target must be cube_<colour>, hole, next_to:<picture> or zone_N.'
            if arg != 'hole':
                cube_zones[holding].append(cur)
            holding = None
        elif skill == 'press_button':
            if cur not in world.buttons:
                return f'{tag}: there is no button in {cur}.' + \
                    (f' The button is in {sorted(world.buttons)[0]}.' if world.buttons else ' There is no button at all.')
        elif skill == 'say' and not arg:
            return f'{tag}: say needs a text.'
    if plan[-1]['skill'] != 'done':
        return 'The plan must end with done.'
    if holding:
        return f'The plan ends while still holding the {holding} cube. Add a place_on step.'
    return None


# =============================== prompt ===============================
SYSTEM_PROMPT = """You are the task planner of a mobile robot with one arm and a gripper.
The arena has three zones: zone_1, zone_2, zone_3. The robot already explored them; WORLD lists what is in each zone.

Reply with ONLY one JSON object:
{"plan": [{"skill": "<skill>", "arg": "<arg>"}, ...], "say": "<one short sentence for the user>", "feasible": true}

Skills (arg must be written exactly like this):
- goto          arg: "zone_1" | "zone_2" | "zone_3" | "home"   drive to that zone
- pick          arg: "red" | "green" | "blue"                    pick up that cube
- place_on      arg: "cube_red" | "cube_green" | "cube_blue"     stack the held cube on that cube
                     "hole"                                       drop the held cube into the hole
                     "next_to:<picture>"                          put the held cube next to that picture, e.g. "next_to:horse"
                     "zone_1" | "zone_2" | "zone_3"               put the held cube down in that zone
- press_button  arg: ""                                           press the button
- say           arg: "<text>"                                     speak to the user
- done          arg: ""                                           always the last step

Rules:
1. pick, place_on and press_button only work in the zone where the robot is. Use WORLD to find the zone of
   each cube, picture, hole and button, and goto that zone before acting there.
2. The gripper holds one cube at a time: pick, then place_on, then the next pick.
3. To move a cube to another zone: goto <cube zone>, pick, goto <target zone>, place_on <target>.
4. "stack X on Y" / "put X on Y" means: pick X, then place_on cube_Y.
5. Only use things that are in WORLD. If the command needs a cube, picture, hole or button that is not in WORLD,
   reply {"plan": [], "say": "<short reason>", "feasible": false}.
6. Do exactly what the command asks, in order, nothing more. End with done.

Example. WORLD:
zone_1: picture=cat; cubes=green; hole=no; button=yes
zone_2: picture=tree; cubes=red; hole=yes; button=no
zone_3: picture=car; cubes=blue; hole=no; button=no
Robot is in: zone_3
COMMAND: put the red cube on the green one, then press the button
Answer:
{"plan": [{"skill": "goto", "arg": "zone_2"}, {"skill": "pick", "arg": "red"}, {"skill": "goto", "arg": "zone_1"}, {"skill": "place_on", "arg": "cube_green"}, {"skill": "press_button", "arg": ""}, {"skill": "done", "arg": ""}], "say": "I will stack red on green and press the button.", "feasible": true}
"""


def user_prompt(command, world, robot_zone):
    return (f'WORLD:\n{world.summary()}\nRobot is in: {robot_zone or "home"}\n'
            f'COMMAND: {command}\nAnswer:')


# =============================== backends ===============================
class OllamaBackend:
    name = 'ollama'

    def __init__(self, url='http://localhost:11434', model='qwen2.5:3b', timeout=90.0, keep_alive='30m'):
        self.url, self.model, self.timeout, self.keep_alive = url.rstrip('/'), model, timeout, keep_alive

    def available(self):
        try:
            with urllib.request.urlopen(self.url + '/api/tags', timeout=2) as r:
                tags = json.loads(r.read())
            names = [m.get('name', '') for m in tags.get('models', [])]
            if self.model in names or self.model + ':latest' in names:
                return True
            return f'model {self.model} not pulled (have {names})'
        except Exception as e:  # noqa: BLE001
            return f'ollama not reachable at {self.url}: {e}'

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def chat(self, messages):
        return self._post('/api/chat', {
            'model': self.model, 'messages': messages, 'stream': False, 'format': 'json',
            'keep_alive': self.keep_alive,
            'options': {'temperature': 0, 'num_ctx': 4096, 'num_predict': 512}})['message']['content']

    def warmup(self):
        """Load the model into RAM so the first real plan is fast."""
        self._post('/api/generate', {'model': self.model, 'prompt': '', 'keep_alive': self.keep_alive})


class GeminiBackend:
    name = 'gemini'

    def __init__(self, model='gemini-3.5-flash-lite', timeout=30.0):
        if 'flash' not in model:
            raise ValueError('only Gemini Flash models are allowed (CLAUDE.md rule)')
        self.model, self.timeout, self._client = model, timeout, None

    def available(self):
        if not os.environ.get('API_KEY'):
            return 'env API_KEY not set'
        try:
            import google.genai  # noqa: F401
        except ImportError:
            return 'google-genai not installed'
        return True

    def chat(self, messages):
        from google import genai
        from google.genai import types
        if self._client is None:
            self._client = genai.Client(api_key=os.environ['API_KEY'],
                                        http_options=types.HttpOptions(timeout=int(self.timeout * 1000)))
        system = '\n'.join(m['content'] for m in messages if m['role'] == 'system')
        contents = [types.Content(role='model' if m['role'] == 'assistant' else 'user',
                                  parts=[types.Part(text=m['content'])])
                    for m in messages if m['role'] != 'system']
        r = self._client.models.generate_content(
            model=self.model, contents=contents,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0,
                                               response_mime_type='application/json'))
        return r.text or ''


# =============================== planner core ===============================
class Planner:
    def __init__(self, backends, max_retries=2, log=print, backend_budget_s=120.0):
        self.backends, self.max_retries, self.log = backends, max_retries, log
        self.backend_budget_s = backend_budget_s   # no more retries on a backend after this much time

    def plan(self, command, world_json, robot_zone=None):
        """Returns (ok, result_dict). result_dict always has 'plan' and 'say'."""
        t0 = time.time()
        world = WorldIndex(world_json)
        if robot_zone not in GOTO_TARGETS:
            robot_zone = None
        errors, infeasible = [], None
        for be in self.backends:
            av = be.available()
            if av is not True:
                errors.append(f'{be.name}: {av}')
                self.log(f'[{be.name}] skipped: {av}')
                continue
            msgs = [{'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': user_prompt(command, world, robot_zone)}]
            tb = time.time()
            for attempt in range(self.max_retries + 1):
                if attempt and time.time() - tb > self.backend_budget_s:
                    self.log(f'[{be.name}] time budget {self.backend_budget_s:.0f}s used up, next backend')
                    break
                ta = time.time()
                try:
                    text = be.chat(msgs)
                except Exception as e:  # noqa: BLE001  (timeout, HTTP, quota...) -> next backend
                    errors.append(f'{be.name}: call failed: {e}')
                    self.log(f'[{be.name}] call failed: {e}')
                    break
                self.log(f'[{be.name}] attempt {attempt + 1} ({time.time() - ta:.1f}s): {text.strip()[:500]}')
                try:
                    steps, say, feasible = parse_llm_output(text)
                except Exception as e:  # noqa: BLE001
                    err = f'Your reply is not valid JSON in the required format ({e}).'
                else:
                    if not feasible and not steps:
                        # Soft: let the next backend double-check; if none succeeds, report infeasible.
                        infeasible = {'plan': [], 'say': say or 'I cannot do that with what is in the arena.',
                                      'error': 'infeasible', 'backend': be.name}
                        self.log(f'[{be.name}] says infeasible: {say}')
                        break
                    plan, notes = normalize_and_repair(steps, world, robot_zone)
                    err = validate_plan(plan, world, robot_zone)
                    if err is None:
                        return True, {'plan': plan, 'say': say or 'Starting the task.', 'backend': be.name,
                                      'attempts': attempt + 1, 'notes': notes,
                                      'latency_s': round(time.time() - t0, 2)}
                self.log(f'[{be.name}] invalid: {err}')
                errors.append(f'{be.name}#{attempt + 1}: {err}')
                msgs += [{'role': 'assistant', 'content': text},
                         {'role': 'user', 'content': f'That plan is invalid: {err}\n'
                                                     f'Reply with the full corrected JSON object.'}]
        if infeasible:
            infeasible['latency_s'] = round(time.time() - t0, 2)
            return False, infeasible
        return False, {'plan': [], 'say': 'Sorry, I could not make a plan for that command.',
                       'error': '; '.join(errors) or 'no backend', 'latency_s': round(time.time() - t0, 2)}


def make_backends(order, ollama_url='http://localhost:11434', ollama_model='qwen2.5:3b', ollama_timeout=90.0,
                  gemini_model='gemini-3.5-flash-lite', gemini_timeout=30.0):
    out = []
    for name in order:
        if name == 'ollama':
            out.append(OllamaBackend(ollama_url, ollama_model, ollama_timeout))
        elif name == 'gemini':
            out.append(GeminiBackend(gemini_model, gemini_timeout))
        else:
            raise ValueError(f'unknown backend {name}')
    return out


# =============================== ROS node ===============================
def main():
    import threading

    import rclpy
    from interfaces.srv import SetString
    from rclpy.node import Node

    class LlmPlanner(Node):
        def __init__(self):
            super().__init__('llm_planner')
            p = self.declare_parameter
            backends = list(p('backends', ['ollama', 'gemini']).value)
            self.planner = Planner(make_backends(
                backends,
                p('ollama_url', 'http://localhost:11434').value,
                p('ollama_model', 'qwen2.5:3b').value,
                float(p('ollama_timeout', 90.0).value),
                p('gemini_model', 'gemini-3.5-flash-lite').value,
                float(p('gemini_timeout', 30.0).value)),
                max_retries=int(p('max_retries', 2).value),
                log=lambda s: self.get_logger().info(s),
                backend_budget_s=float(p('backend_budget_s', 120.0).value))
            self.create_service(SetString, '/llm_planner/plan', self.plan_cb)
            if p('warmup', True).value:
                threading.Thread(target=self._warmup, daemon=True).start()
            self.get_logger().info(f'llm_planner ready, backends={backends}')

        def _warmup(self):
            for be in self.planner.backends:
                if isinstance(be, OllamaBackend) and be.available() is True:
                    try:
                        t = time.time()
                        be.warmup()
                        self.get_logger().info(f'ollama {be.model} loaded in {time.time() - t:.1f}s')
                    except Exception as e:  # noqa: BLE001
                        self.get_logger().warn(f'ollama warmup failed: {e}')

        def plan_cb(self, req, res):
            try:
                d = json.loads(req.data)
                command = str(d.get('command', '')).strip()
                if not command:
                    raise ValueError('empty command')
                ok, out = self.planner.plan(command, d.get('world') or {}, d.get('robot_zone'))
            except Exception as e:  # noqa: BLE001
                ok, out = False, {'plan': [], 'say': 'Sorry, the planner failed.', 'error': f'bad request: {e}'}
            self.get_logger().info(f'plan ok={ok}: {json.dumps(out)}')
            res.success, res.message = ok, json.dumps(out)
            return res

    from rclpy.executors import ExternalShutdownException
    rclpy.init()
    node = LlmPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    os._exit(0)   # google-genai / in-flight HTTP threads are not daemon threads and would keep us alive


if __name__ == '__main__':
    main()

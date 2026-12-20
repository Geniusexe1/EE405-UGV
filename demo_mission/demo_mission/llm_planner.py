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

Backends (param `backends`, tried in order; default gemini (Flash only) then ollama (local qwen2.5:3b): same
latency on 2026-12-04, Gemini plans need no repair, and ollama would load 2 GB of RAM next to Nav2/YOLO).
Every backend answer is normalised + repaired (missing goto inserted, `done` appended), then validated
by simulating the plan against the world model. Invalid -> the error goes back to the same backend
(max `max_retries` retries), then the next backend, then a clear failure.

The core (`Planner`, `normalize_and_repair`, `validate_plan`, `WorldIndex`) has no ROS dependency,
so it can be tested offline: see demo_mission/scripts/plan_cli.py and demo_mission/test/.
"""
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

ZONES = ['zone_1', 'zone_2', 'zone_3']
GOTO_TARGETS = ZONES + ['home']
COLORS = ['red', 'green', 'blue']
PICTURE_NAMES = ('horse', 'apple', 'cat', 'bicycle', 'cow', 'bird', 'zebra', 'dog', 'airplane')   # the 9 arena pictures
SKILLS = ['goto', 'scan_zone', 'pick', 'place_on', 'press_button', 'say', 'done']
ACTING = {'pick', 'place_on', 'press_button'}


# =============================== world model ===============================
def _norm_pic(name):
    n = str(name).strip().lower()
    for _ in range(2):
        n = re.sub(r'^(next_to:|pic_|picture_|the |a |an |the_)', '', n)
    return re.sub(r'[\s\-]+', '_', n.strip(' ."\''))


STACK_XY = 0.035          # m: a cube whose centre is this close (xy) to another and higher sits on it
STACK_DZ = (0.012, 0.08)  # m: z difference range for "on top of"
HOLE_XY = 0.05            # m: a cube this close (xy) to a hole is in the hole (not usable any more)


def _xy(it):
    try:
        return float(it['x']), float(it['y']), float(it.get('z') or 0.0)
    except (KeyError, TypeError, ValueError):
        return None


class WorldIndex:
    """Which zone holds which cube / hole / button / picture, and which cubes are stacked (from xyz)."""

    def __init__(self, world):
        if isinstance(world, str):
            world = json.loads(world) if world.strip() else {}
        world = world or {}
        self.cubes = {c: [] for c in COLORS}      # colour -> list of zones (duplicates allowed)
        self.holes, self.buttons = set(), set()
        self.pics = {}                            # picture name -> set(zones)
        self.on = {}                              # bottom colour -> colour directly on top of it
        self.in_hole = []                         # colours already dropped into a hole
        self.on_box = set()                       # colours standing ON the hole box (too high to stack on)
        self.box_zones_known = False              # True when the world model marks box cubes (real robot)
        items = [it for it in (world.get('items', []) or []) if it.get('zone') in ZONES]
        holes_xyz = [(it['zone'], _xy(it)) for it in items if str(it.get('label', '')).lower() == 'hole']
        cube_xyz = []                             # (colour, zone, xyz)
        for it in items:
            label, zone = str(it.get('label', '')).lower(), it.get('zone')
            if label.startswith('cube_') and label[5:] in self.cubes:
                p = _xy(it)
                # A cube the cube detector SEES on the box top is not in the hole, however near the opening it
                # stands (12-12: the routine stages the cube 4.5 cm beside the opening; after a failed insertion the
                # scan found it there and every planner answered "there is no blue cube")
                seen_now = str(it.get('source', '')) == 'yolo' and not it.get('in_hole')
                if it.get('in_hole') or (p and not seen_now and any(hz == zone and h and math.hypot(p[0] - h[0], p[1] - h[1]) < HOLE_XY
                                                   for hz, h in holes_xyz)):
                    self.in_hole.append(label[5:])
                    continue
                self.cubes[label[5:]].append(zone)
                if 'on_box' in it:
                    self.box_zones_known = True
                    if it.get('on_box'):
                        self.on_box.add(label[5:])
                if p:
                    cube_xyz.append((label[5:], zone, p))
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
        # stacks: each cube sits on the nearest lower cube within STACK_XY (one cube per colour assumed)
        for c, z, p in cube_xyz:
            below = [(p[2] - q[2], b) for b, zb, q in cube_xyz
                     if b != c and zb == z and math.hypot(p[0] - q[0], p[1] - q[1]) < STACK_XY
                     and STACK_DZ[0] < p[2] - q[2] < STACK_DZ[1]]
            if below:
                b = min(below)[1]
                if b not in self.on:
                    self.on[b] = c
        # A cube under another one is often invisible to the camera (after a world-model reset the
        # re-scan only sees the top). There is exactly one cube per colour, so if a cube sits >= one
        # level above the lowest cube seen, nothing known is under it, and exactly ONE colour is
        # unaccounted for, that colour must be under it (sim: "stack all cubes ..." became
        # "infeasible" because red was hidden under blue).
        self.inferred = []
        if cube_xyz:
            low = min(q[2] for _, _, q in cube_xyz)
            supported = set(self.on.values())
            missing = [c for c in COLORS if not self.cubes[c] and c not in self.in_hole]
            for c, z, p in sorted(cube_xyz, key=lambda t: t[2][2]):
                if len(missing) == 1 and p[2] - low > STACK_DZ[0] + 0.01 and c not in supported:
                    m = missing.pop()
                    self.cubes[m].append(z)
                    cube_xyz.append((m, z, (p[0], p[1], p[2] - 0.03)))
                    self.on[m] = c
                    supported.add(c)
                    self.inferred.append(f'{m} cube (hidden under {c} in {z})')

    def stacks(self):
        """Lists of colours bottom -> top for every stack of >= 2 cubes."""
        tops = set(self.on.values())
        out = []
        for b in self.on:
            if b in tops:
                continue
            chain = [b]
            while chain[-1] in self.on and self.on[chain[-1]] not in chain:
                chain.append(self.on[chain[-1]])
            out.append(chain)
        return out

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
            stacks = [st for st in self.stacks() if st[0] in cubes]
            lines.append(f'{z}: picture={",".join(pics) or "none"}; '
                         f'cubes={",".join(cubes) or "none"}; '
                         + (f'stack={" ; ".join("<".join(st) for st in stacks)} (bottom<top); ' if stacks else '')
                         + f'hole={"yes" if z in self.holes else "no"}; '
                         f'button={"yes" if z in self.buttons else "no"}')
        missing = [c for c in COLORS if not self.cubes[c]]
        if getattr(self, 'inferred', None):
            lines.append('Inferred (not seen, but must be there): ' + ', '.join(self.inferred))
        if self.in_hole:
            lines.append(f'Already in the hole (cannot be used): {", ".join(c + " cube" for c in self.in_hole)}')
        if self.on_box:
            lines.append('Standing ON the hole box (can be picked, but NOTHING can be stacked on it there; move it to '
                         'another zone first): ' + ', '.join(c + ' cube' for c in sorted(self.on_box)))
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


def _sanitize_skill(skill, arg):
    """Small models copy the signature into the skill field: "pick(color): red", "press_button()",
    "goto(zone_2)", "place_on(target): next_to:horse". Keep the bare name; recover the arg if missing."""
    s = str(skill).strip().lower()
    m = re.match(r'\s*([a-z_ ]*[a-z_])\s*(?:\((.*?)\))?\s*(?::\s*(.*))?$', s, re.S)
    if not m:
        return s, arg
    name = m.group(1).strip()
    if str(arg).strip() == '':
        after, inner = (m.group(3) or '').strip(), (m.group(2) or '').strip()
        # "pick(color): red" -> red ; "goto(zone_2)" -> zone_2 ; "pick(color)" -> '' (placeholder)
        if after:
            arg = after
        elif inner and inner not in ('zone', 'color', 'colour', 'target', 'text', 'cube_color'):
            arg = inner
    return name, arg


def parse_llm_output(text):
    """LLM text -> (steps, say, feasible). Accepts {"plan":[{"skill","arg"}]} and a few common variants
    (lists of strings like "pick(blue)", {"action":..}, {"skill":"pick","args":["blue"]})."""
    obj = _extract_json(text)
    if isinstance(obj, list):
        obj = {'plan': obj}
    raw = obj.get('plan', obj.get('steps', obj.get('actions', []))) or []
    steps = []
    for s in raw:
        if isinstance(s, str) and re.match(r'\s*(goto|pick|place_on|press_button|say|done)(\s+[^(]|\s*$)', s):
            skill, _, arg = s.strip().partition(' ')          # short form of the fine-tuned model: "goto zone_2"
        elif isinstance(s, str):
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
        skill, arg = _sanitize_skill(skill, '' if arg is None else arg)
        steps.append({'skill': skill, 'arg': str(arg).strip().strip('\'"')})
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
    covered = dict(world.on)      # bottom colour -> colour on top of it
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
            # a cube with other cubes on top: take those off first (top one first), onto this zone's desk.
            # LLMs forget this all the time ("stack blue on red then put red next to the apple").
            if skill == 'pick' and arg in cube_zones and cur in cube_zones[arg] and not holding and covered.get(arg):
                chain = [arg]
                while covered.get(chain[-1]) and covered[chain[-1]] not in chain:
                    chain.append(covered[chain[-1]])
                for top in reversed(chain[1:]):
                    notes.append(f'inserted pick {top} + place_on {cur} (it was on top of the {arg} stack)')
                    out += [{'skill': 'pick', 'arg': top}, {'skill': 'place_on', 'arg': cur}]
                    for k in [k for k, v in covered.items() if v == top]:
                        del covered[k]
            # cube bookkeeping so later gotos are inserted correctly
            if skill == 'pick' and arg in cube_zones and cur in cube_zones[arg]:
                cube_zones[arg].remove(cur)
                for k in [k for k, v in covered.items() if v == arg]:
                    del covered[k]
                holding = arg
            elif skill == 'place_on' and holding:
                if arg != 'hole':
                    cube_zones[holding].append(cur)
                if arg.startswith('cube_') and arg[5:] in COLORS and arg[5:] != holding:
                    covered[arg[5:]] = holding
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
    # removing a goto can leave a goto to the zone the robot is already in: drop those too
    final, cur = [], robot_zone if robot_zone in GOTO_TARGETS else None
    for s in kept:
        if s['skill'] == 'goto':
            if s['arg'] == cur:
                notes.append(f'dropped redundant goto {cur}')
                continue
            cur = s['arg']
        final.append(s)
    return final, notes


_C = r'(red|green|blue)(?:\s+(?:cube|block|one))?'
_ON = r'\s+(?:on\s+top\s+of|onto|on|upon|above|over)\s+(?:the\s+)?'
_CHAIN = re.compile(_C + r'(?:' + _ON + _C + r')+')
_STACK_WORD = re.compile(r'\b(stack|tower|pile)\b')
_CLAUSE_END = re.compile(r'[,.;]?\s*(?:and\s+)?(?:then\s+)?\b(put|place|press|push|drop|move|go|pick|bring|say|'
                         r'tell)\b')


def _norm_cmd(command):
    """Lower case, single spaces, and the many ways of writing "on top of" made one: 'ontop of', 'on-top',
    'atop' (hardware 2026-12-10: "stack blue ontop of red ontop of green" was read as a plain list
    blue, red, green = blue at the BOTTOM, and the validator then rejected the LLM's correct plan)."""
    t = re.sub(r'\s+', ' ', command.lower()).strip().replace('the very top', 'top')
    t = re.sub(r'\bon[- ]?top(?:\s+of)?\b(?=\s+(?:the\s+)?(?:red|green|blue)\b)|\batop\b', 'on top of', t)
    return re.sub(r'\bon-top\b|\bontop\b', 'on top', t)


_REF_PREP = r'(?:at|near|next to|beside|by|in front of|from|with|in|on|of)'


def resolve_refs(command, world, empty=None):
    """Cubes named by WHERE they are -> by colour: "the cube at the cat" / "the cat's cube" / "the cube in zone 2"
    become "the green cube" when exactly one cube is in that zone (the arena starts with one cube per desk).
    Hardware 2026-12-10: "stack cube at cat ontop of cube at apple then press red button" was understood by
    neither the rules nor the LLMs; the only "valid" plan left was pressing the button."""
    text = _norm_cmd(command)
    if world is None:
        return text

    def colour_in(zone):
        here = [c for c in COLORS if zone in world.cubes.get(c, [])]
        return here[0] if len(here) == 1 else None

    def zone_of(pic, zn):
        if zn:
            return f'zone_{zn}'
        zs = sorted(world.pics.get(pic, []))
        return zs[0] if len(zs) == 1 else None

    pics = '|'.join(PICTURE_NAMES)

    def sub(m):
        zone = zone_of(m.groupdict().get('pic'), m.groupdict().get('zn'))
        c = colour_in(zone or '')
        if c is None and zone and empty is not None and not any(zone in world.cubes.get(k, []) for k in COLORS):
            empty.append(f'cube at the {m.group("pic")}' if m.groupdict().get('pic') else f'cube in {zone.replace("_", " ")}')
        return f'{c} cube' if c else m.group(0)

    # "cube at (the) cat", "cube in zone 2" -- not after a colour word ("the red cube next to the cat" is a move)
    # nor after every / each / all / any ("move every cube next to the airplane" is a move of ALL cubes)
    text = re.sub(rf'(?<!red )(?<!green )(?<!blue )(?<!every )(?<!each )(?<!all )(?<!any )\b(?:cube|block|one)\s+'
                  # "the cube THAT IS at the bird", "the cube sitting by the cat" (12-17: heard without these words the
                  # rules read "the cube that is at the bird on top of the blue cube" as "blue next to the bird" and
                  # threw out qwen's correct plan)
                  rf'(?:(?:that|which)\s+(?:is|sits|stands|lies|was)\s+|that\'s\s+|(?:located|sitting|standing|placed|lying)\s+)?'
                  rf'{_REF_PREP}\s+(?:the\s+)?'
                  rf'(?:(?P<pic>{pics})s?\b(?:\s+picture)?|zone[ _]?(?P<zn>[123])\b)', sub, text)
    # "the cat's cube", "the cat cube", "zone 2's cube"
    text = re.sub(rf'\b(?:(?P<pic>{pics})|zone[ _]?(?P<zn>[123]))(?:\'s|s)?\s+(?:cube|block)\b', sub, text)
    return text


def parse_stack_goals(command):
    """Stacks the command asks for, as lists of colours BOTTOM -> TOP; ['*'] = "stack all the cubes" (any order).
      "stack blue on red"                         -> [['red', 'blue']]
      "stack red on blue on green"                -> [['green', 'blue', 'red']]
      "stack all cubes red then blue then green"  -> [['red', 'blue', 'green']]   (first named = bottom)
      "make a tower blue green red"               -> [['blue', 'green', 'red']]
      "stack all the cubes"                       -> [['*']]"""
    text = _norm_cmd(command)
    goals, spans = [], []
    for m in _CHAIN.finditer(text):
        cols = re.findall(r'red|green|blue', m.group(0))
        goals.append(cols[::-1])
        spans.append((m.start(), m.end()))
    for m in _STACK_WORD.finditer(text):
        start = m.end()
        end_m = _CLAUSE_END.search(text, start)
        end = end_m.start() if end_m else len(text)
        if any(a < end and b > m.start() for a, b in spans):
            continue      # "stack blue on red" -> already an on-chain
        seg = text[start:end]
        cols = re.findall(r'red|green|blue', seg)
        if len(cols) >= 2:
            goals.append(cols)
        elif not cols and re.search(r'\ball\b|\bthe cubes\b|\bevery', text[max(0, m.start() - 12):end]):
            goals.append(['*'])
    return goals


_OTHER_COLOURS = ('yellow', 'orange', 'purple', 'pink', 'white', 'black', 'brown', 'grey', 'gray', 'cyan', 'violet')
_CLAUSE_SPLIT = re.compile(r'\bthen\b|\band\b|\bafter that\b|\bafterwards\b|[,;.]')


def _cube_text(command):
    """Lower-case command with 'red button' -> 'button' (that red is not a cube)."""
    return re.sub(r'\b(red|green|blue)\s+(button|switch)\b', 'button', _norm_cmd(command))


def missing_things(command, world):
    """What the command names that is NOT in the arena (cube colours, pictures, hole, button). [] = all there."""
    text = _cube_text(command)
    out = []
    for c in COLORS:
        if re.search(rf'\b{c}\b', text) and not world.cubes[c] and c not in world.in_hole:
            out.append(f'{c} cube')
    out += [f'{c} cube' for c in _OTHER_COLOURS if re.search(rf'\b{c}\b', text)]
    for pic in PICTURE_NAMES:
        if re.search(rf'\b{pic}s?\b', text) and pic not in world.pics:
            out.append(f'{pic} picture')
    if re.search(r'\bhole\b', text) and not world.holes:
        out.append('hole')
    if re.search(r'\b(button|switch)\b', text) and not world.buttons:
        out.append('button')
    return out


def parse_move_goals(command, world):
    """Simple per-clause goals: [('press',), ('hole', colour), ('zone', colour, zone, words)].
    Only clauses with exactly ONE cube colour and one destination count (anything fancier is left to the LLM)."""
    goals = []
    m = re.search(r'\b(?:swap|switch|exchange|replace|trade)\b[^,;.]*?\b(red|green|blue)\b[^,;.]*?\b(?:and|with|by)\b'
                  r'[^,;.]*?\b(red|green|blue)\b', _cube_text(command))
    if m and m.group(1) != m.group(2) and world.cubes[m.group(1)] and world.cubes[m.group(2)]:
        a, b = m.group(1), m.group(2)
        za, zb = world.cubes[a][0], world.cubes[b][0]
        if za != zb:
            goals += [('zone', a, zb, f'where the {b} cube was'), ('zone', b, za, f'where the {a} cube was')]
        return goals
    for clause in _CLAUSE_SPLIT.split(_cube_text(command)):
        cols = re.findall(r'\b(red|green|blue)\b', clause)
        if re.search(r'\b(press|push|hit|click)\b', clause) and 'button' in clause:
            goals.append(('press',))
        if len(set(cols)) != 1 or _STACK_WORD.search(clause):
            continue
        c = cols[0]
        if re.search(r'\b(in|into|inside|down)\s+(the\s+)?hole\b', clause):
            goals.append(('hole', c))
            continue
        pics = [p_ for p_ in PICTURE_NAMES if re.search(rf'\b{p_}s?\b', clause) and p_ in world.pics]
        zs = re.findall(r'\bzone[ _]?([123])\b', clause)
        if len(pics) == 1 and not zs:
            goals.append(('zone', c, sorted(world.pics[pics[0]])[0], f'next to the {pics[0]}'))
        elif len(zs) == 1 and not pics and re.search(r'\b(to|in|into|at)\s+zone', clause):
            goals.append(('zone', c, f'zone_{zs[0]}', f'in zone {zs[0]}'))
    return goals


def check_move_goals(goals, events):
    """events: [('press', zone) | ('place', colour, zone, arg)] from the simulated plan."""
    for g in goals:
        if g[0] == 'press' and not any(e[0] == 'press' for e in events):
            return 'The command asks to press the button, but the plan has no press_button step.'
        if g[0] == 'hole' and not any(e[0] == 'place' and e[1] == g[1] and e[3] == 'hole' for e in events):
            return f'The command asks to put the {g[1]} cube in the hole: pick {g[1]}, goto the hole zone, place_on hole.'
        if g[0] == 'zone' and not any(e[0] == 'place' and e[1] == g[1] and e[2] == g[2] and e[3] != 'hole'
                                      for e in events):
            return (f'The command asks to put the {g[1]} cube {g[3]} ({g[2]}), but the plan never puts the {g[1]} '
                    f'cube down there: pick {g[1]}, goto {g[2]}, place_on it there.')
    return None


def check_stack_goals(goals, world, covered, history=None):
    """Error message if the stacks (covered: bottom -> top colour) do not match the command, else None.
    history: the covered-states after every step. A goal counts as done if the plan built it at ANY point:
    "stack blue on red then put red next to the apple" has to take the stack apart again afterwards."""
    for g in goals:
        if history and any(check_stack_goals([g], world, h) is None for h in history):
            continue
        if g == ['*']:
            avail = [c for c in COLORS if world.cubes[c]]
            if len(avail) < 2:
                return 'The command asks to stack all cubes, but there are fewer than 2 cubes.'
            bottoms = [c for c in avail if c not in covered.values()]
            best = []
            for b in bottoms:
                chain = [b]
                while chain[-1] in covered and covered[chain[-1]] not in chain:
                    chain.append(covered[chain[-1]])
                best = max(best, chain, key=len)
            if len(best) < len(avail):
                return (f'The command asks to stack ALL cubes ({", ".join(avail)}) into ONE stack, but the plan ends '
                        f'with stack {"<".join(best) or "none"} (bottom<top). Pick each cube and place_on the cube '
                        f'that is currently on top of the stack.')
            continue
        missing = [c for c in g if not world.cubes[c]]
        if missing:
            return (f'The command needs the {missing[0]} cube, which is not in WORLD. Reply with an empty plan and '
                    f'"feasible": false.')
        wrong = [(lo, hi) for lo, hi in zip(g, g[1:]) if covered.get(lo) != hi]
        if wrong:
            steps = ', then '.join(f'pick {hi} -> place_on cube_{lo}' for lo, hi in zip(g, g[1:]))
            have = '; '.join(f'{v} on {k}' for k, v in covered.items()) or 'no stacks'
            zone = world.cubes[g[0]][0]
            return (f'Wrong stack. The command wants (bottom to top) {" < ".join(g)}: the FIRST colour is the '
                    f'bottom. Leave the {g[0]} cube where it is ({zone}) and do: {steps}. '
                    f'Your plan ends with: {have}.')
    return None


# =============================== command parser (rules) ===============================
# Understands the common command shapes well enough to (a) check an LLM plan against what was asked and
# (b) write the plan itself when every LLM failed. Anything it does not understand -> None (no rule checks).
_VERBS = (r'put|place|press|push|hit|click|drop|throw|move|go|return|come|pick|bring|carry|take|stack|pile|'
          r'build|make|swap|switch|exchange|replace|trade|unstack|dismantle|say|tell|'
          # 2026-12-10 (paraphrase test): a clause starting with a verb missing here was glued to the clause before
          # it and silently lost ("place red on green, then shift green to the horse" = only the stack)
          r'shift|position|transfer|set|head|shove|relocate|transport|insert|slide|deliver|send|lay|leave|get|'
          r'construct|assemble|create|arrange|putting|placing|stacking|moving|pressing|dropping|bringing|taking|'
          r'going|pushing|shifting|positioning|transferring|heading|relocating')
_VERB_SPLIT = re.compile(rf'(?:[,;.]|\band\b|\bthen\b|\bafter that\b|\bafterwards\b|\bfirst\b|\bfinally\b|\bnext\b|'
                         rf'\bbefore\b|\bsubsequently\b|\bfinish by\b|\bend by\b|\bfollowed by\b|\bfollowing this by\b|\bafter which\b)+'
                         rf'\s*(?=(?:please\s+)?(?:{_VERBS})\b)')
_POLITE = re.compile(r'^(?:(?:hey|hi|hello|ok|okay|robot|now|please|first of all|first)\b[\s,!.]*)+|'
                     r'^(?:(?:hey|hi|ok|okay|robot|please)\b[\s,!.]*)*(?:could|can|would|will) you (?:please |kindly )?'
                     r'(?:mind |be so kind as to )?|'
                     r'^i (?:want|need|would like|\'d like) you to (?:please )?(?:first )?')


def _plain(command):
    """Greeting / politeness in front of the command removed ("hey robot, could you please stack ...")."""
    t = command.strip()
    for _ in range(3):
        t2 = _POLITE.sub('', t, count=1).strip()
        if t2 == t:
            break
        t = t2
    return re.sub(r'[\s,]*\b(?:please|right away|right now|for me|thanks|thank you)\b[\s.!?]*$', '', t).strip() or command
_ALL = re.compile(r'\b(all|every|everything|each|both)\b')


def resolve_pronouns(command):
    """'bring blue to the cat and stack it on red' -> '... stack blue on red' (it/that one = last cube named)."""
    out, last = [], None
    for tok in re.findall(r'[a-z_0-9]+|[^a-z_0-9\s]+', _cube_text(command)):
        if tok in COLORS:
            last = tok
        elif tok in ('it', 'that') and last:
            tok = last
        out.append(tok)
    return re.sub(r'\s+([,;.])', r'\1', ' '.join(out))


def parse_actions(command, world):
    """Ordered high-level actions the command asks for, or None if a part is not understood:
    ('stack', top, bottom) ('move', colour, zone, target_arg) ('hole', colour) ('press',) ('home',) ('unstack', colour)"""
    text = _plain(resolve_pronouns(command))
    acts = []
    here = {c: (z[0] if z else None) for c, z in world.cubes.items()}   # where each cube will be
    on = dict(world.on)
    last_top = None

    def top_of(c):
        for _ in range(len(COLORS)):
            if c not in on:
                break
            c = on[c]
        return c

    def clear_above(c):
        # the gripper holds ONE cube: before c is picked (or covered) everything standing on it is taken off
        for _ in range(len(COLORS)):
            if c not in on:
                break
            c = on.pop(c)

    def do_stack(hi, lo, any_order=False):
        nonlocal last_top
        for k in [k for k, v in on.items() if v == hi]:
            del on[k]
        # "stack red on green" while green stands (anywhere) above red made a loop red>..>green>red here and
        # top_of never returned (found 2026-12-10 by the dataset generator; would have hung the planner node)
        clear_above(hi)
        clear_above(lo)
        on[lo] = hi
        here[hi] = here[lo]
        acts.append(('stack', hi, lo) + (('any',) if any_order else ()))   # 'any': order is free
        last_top = hi

    def do_move(c, zone, arg):
        nonlocal last_top
        for k in [k for k, v in on.items() if v == c]:
            del on[k]
        clear_above(c)
        here[c] = zone
        acts.append(('move', c, zone, arg))
        last_top = c

    present = [c for c in COLORS if world.cubes[c]]
    for clause in [c.strip() for c in _VERB_SPLIT.split(text) if c.strip(' ,;.')]:
        cols = [c for c in re.findall(r'\b(red|green|blue)\b', clause)]
        everything = bool(_ALL.search(clause)) or bool(re.search(r'\b(the )?cubes\b', clause))
        n0 = len(acts)
        if re.search(r'\b(press|push|hit|click)\b', clause) and 'button' in clause:
            n = 3 if re.search(r'\b(three times|3 times|thrice)\b', clause) else \
                2 if re.search(r'\b(twice|two times|2 times|again)\b', clause) else 1
            acts += [('press',)] * n
            continue
        m = re.search(r'\b(?:swap|switch|exchange|replace|trade)\b.*?\b(red|green|blue)\b.*?\b(red|green|blue)\b', clause)
        if m and m.group(1) != m.group(2):
            a, b = m.group(1), m.group(2)
            za, zb = here.get(a), here.get(b)
            if not za or not zb:
                return None
            if za != zb:
                do_move(a, zb, zb)
                do_move(b, za, za)
            continue
        if re.search(r'\b(apart|unstack|dismantle|take down|separate)\b', clause):
            tops = []
            for bottom in [b for b in on if b not in on.values()]:
                chain = [bottom]
                while chain[-1] in on and on[chain[-1]] not in chain:
                    chain.append(on[chain[-1]])
                tops += chain[:0:-1]
            if not tops:
                return None
            for t in tops:
                for k in [k for k, v in on.items() if v == t]:
                    del on[k]
                acts.append(('unstack', t))
            continue
        goals = parse_stack_goals(clause)
        if goals:
            for g in goals:
                free = g == ['*']
                if g == ['*']:
                    if len(present) < 2:
                        return None
                    base = [c for c in present if c not in on.values()]       # keep an existing stack's bottom
                    g = sorted(present, key=lambda c: (c not in on, c not in base))
                    chain = [g[0]]
                    while chain[-1] in on and on[chain[-1]] not in chain:
                        chain.append(on[chain[-1]])
                    g = chain + [c for c in present if c not in chain]
                for lo, hi in zip(g, g[1:]):
                    if on.get(lo) != hi:
                        do_stack(hi, lo, free)
            continue
        if re.search(r'\bon top\b', clause) and len(set(cols)) == 1 and last_top and last_top != cols[0]:
            do_stack(cols[0], top_of(last_top))
            continue
        who = present if (everything and not cols) else list(dict.fromkeys(cols))
        if re.search(r'\b(in|into|inside|down)\s+(the\s+)?hole\b', clause) and who:
            for c in who:
                acts.append(('hole', c))
                here[c] = 'hole'
            continue
        pics = [p_ for p_ in PICTURE_NAMES if re.search(rf'\b{p_}s?\b', clause) and p_ in world.pics]
        zs = re.findall(r'\bzone[ _]?([123])\b', clause)
        # "put red next to the bicycle and green next to the airplane": colour/destination pairs in order
        pairs = re.findall(r'\b(red|green|blue)\b(?:(?!\b(?:red|green|blue)\b).)*?\b(?:(' + '|'.join(PICTURE_NAMES)
                           + r')s?|zone[ _]?([123]))\b', clause)
        if len(pairs) >= 2 and len(pairs) == len(cols) == len(pics) + len(zs):
            for c, pic, zn in pairs:
                zone = sorted(world.pics[pic])[0] if pic else f'zone_{zn}'
                do_move(c, zone, f'next_to:{pic}' if pic else zone)
            continue
        if who and len(pics) + len(zs) == 1:
            zone = sorted(world.pics[pics[0]])[0] if pics else f'zone_{zs[0]}'
            arg = f'next_to:{pics[0]}' if pics else zone
            for c in who:
                if not (everything and not cols and here.get(c) == zone):   # "all cubes": those already there stay
                    do_move(c, zone, arg)
            continue
        if re.search(r'\b(home|start|starting (position|point|pose))\b', clause) and not cols:
            acts.append(('home',))
            continue
        if len(acts) == n0:
            return None
    return acts or None


def rule_plan(command, world, robot_zone=None):
    """Plan written by the rules alone (no LLM): (steps, None) or (None, why)."""
    acts = parse_actions(command, world)
    if not acts:
        return None, 'command not understood by the rules'
    steps = []
    where = {c: (z[0] if z else None) for c, z in world.cubes.items()}
    boxed = set(getattr(world, 'on_box', ()))
    # A cube that a LATER action has to pick but that is buried now is dug out FIRST. Otherwise the stack an
    # earlier action builds on top of it gets taken apart again ("stack blue on red, then put green on top" with
    # red standing on green ended with blue beside red; found in the training data 2026-12-10).
    under = {hi: lo for lo, hi in world.on.items()}
    for a in acts[1:]:
        if a[0] not in ('stack', 'move', 'hole') or a[1] not in world.on:
            continue
        chain = [a[1]]
        while chain[-1] in world.on and world.on[chain[-1]] not in chain and world.on[chain[-1]] in under:
            chain.append(world.on[chain[-1]])
        for c in chain[:0:-1]:                                  # top first; each goes down on its own desk
            if under.pop(c, None) is not None and where.get(c):
                steps += [{'skill': 'pick', 'arg': c}, {'skill': 'place_on', 'arg': where[c]}]
                boxed.discard(c)
    for a in acts:
        if a[0] == 'stack':
            # a bottom cube on the hole box is too high to stack on: move it to a normal desk first
            if a[2] in boxed:
                dest = where.get(a[1]) if where.get(a[1]) and where.get(a[1]) not in world.holes else \
                    next((z for z in ZONES if z not in world.holes), None)
                if dest is None:
                    return None, 'every zone has a hole box'
                steps += [{'skill': 'pick', 'arg': a[2]}, {'skill': 'goto', 'arg': dest}, {'skill': 'place_on', 'arg': dest}]
                where[a[2]] = dest
                boxed.discard(a[2])
            steps += [{'skill': 'pick', 'arg': a[1]}, {'skill': 'place_on', 'arg': f'cube_{a[2]}'}]
            where[a[1]] = where.get(a[2])
            # a cube that was picked up no longer stands on the box (2026-12-10: the stale flag made the rules
            # take a cube they had just stacked off again and build the tower somewhere else)
            boxed.discard(a[1])
        elif a[0] == 'move':
            steps += [{'skill': 'pick', 'arg': a[1]}, {'skill': 'goto', 'arg': a[2]}, {'skill': 'place_on', 'arg': a[3]}]
            where[a[1]] = a[2]
            boxed.discard(a[1])
        elif a[0] == 'hole':
            if not world.holes:
                return None, 'no hole'
            steps += [{'skill': 'pick', 'arg': a[1]}, {'skill': 'goto', 'arg': sorted(world.holes)[0]},
                      {'skill': 'place_on', 'arg': 'hole'}]
        elif a[0] == 'unstack':
            z = world.cubes[a[1]][0] if world.cubes[a[1]] else None
            if not z:
                return None, f'no {a[1]} cube'
            steps += [{'skill': 'pick', 'arg': a[1]}, {'skill': 'place_on', 'arg': z}]
        elif a[0] == 'press':
            steps.append({'skill': 'press_button', 'arg': ''})
        elif a[0] == 'home':
            steps.append({'skill': 'goto', 'arg': 'home'})
    plan, _ = normalize_and_repair(steps + [{'skill': 'done', 'arg': ''}], world, robot_zone)
    # normalize drops a goto that is followed by another goto; a final "go home" must survive
    if acts[-1] == ('home',) and (len(plan) < 2 or plan[-2] != {'skill': 'goto', 'arg': 'home'}):
        plan.insert(len(plan) - 1, {'skill': 'goto', 'arg': 'home'})
    err = validate_plan(plan, world, robot_zone, command)
    return (plan, None) if err is None else (None, err)


def check_actions(acts, events, history):
    """LLM plan vs the parsed command: every asked stack / move / hole drop / button press must happen."""
    presses = sum(1 for e in events if e[0] == 'press')
    want = sum(1 for a in acts if a[0] == 'press')
    if presses < want:
        return f'The command asks to press the button {want} time(s); the plan has {presses} press_button step(s).'
    for a in acts:
        if a[0] == 'stack' and len(a) == 3 and not any(h.get(a[2]) == a[1] for h in history):
            return (f'The command asks for the {a[1]} cube ON the {a[2]} cube, but the plan never does: '
                    f'pick {a[1]}, goto the zone of the {a[2]} cube, place_on cube_{a[2]}.')
        if a[0] == 'hole' and not any(e[0] == 'place' and e[1] == a[1] and e[3] == 'hole' for e in events):
            return f'The command asks to put the {a[1]} cube in the hole: pick {a[1]}, goto the hole zone, place_on hole.'
        if a[0] == 'move' and not any(e[0] == 'place' and e[1] == a[1] and e[2] == a[2] and e[3] != 'hole'
                                      for e in events):
            return (f'The command asks to bring the {a[1]} cube to {a[2]}, but the plan never puts it down there: '
                    f'pick {a[1]}, goto {a[2]}, place_on {a[3]}.')
        if a[0] == 'unstack' and not any(e[0] == 'place' and e[1] == a[1] and not str(e[3]).startswith('cube_')
                                         for e in events):
            return f'The command asks to take the stack apart: pick {a[1]} and place_on the zone it is in.'
    return None



def validate_plan(plan, world, robot_zone=None, command=None):
    """Simulate the plan against the world. Returns an error message, or None if valid.
    With `command`, also checks that stacks asked for in the command are built in the right order."""
    if not plan or all(s['skill'] in ('done', 'say') for s in plan):
        return 'The plan has no actions.'
    # a picture named in the command must be the picture the plan uses: never substitute another one
    # (sim: Gemini said "no horse", the fallback LLM then placed the cube next to the apple instead)
    if command:
        asked = {w for w in PICTURE_NAMES if re.search(r'\b' + w + r's?\b', command.lower())}
        used = {_norm_pic(s['arg'][len('next_to:'):]) for s in plan
                if s['skill'] == 'place_on' and str(s['arg']).startswith('next_to:')}
        wrong = used - asked if asked else set()
        if wrong:
            return (f'The command asks for the {", ".join(sorted(asked))} picture, but the plan uses '
                    f'{", ".join(sorted(wrong))}. Never substitute a different picture: if the asked '
                    f'picture is not in WORLD, return {{"plan": [], "feasible": false}}.')
    cur = robot_zone if robot_zone in GOTO_TARGETS else None
    cube_zones = {c: list(z) for c, z in world.cubes.items()}
    covered = dict(world.on)   # colour -> colour stacked on top of it (stacks already in the world)
    on_box = set(getattr(world, 'on_box', ()))    # cubes standing on the hole box (see place_on cube_<c>)
    holding = None
    history = []                # covered-state after each step (stack goals may be undone later)
    events = []                 # ('place', colour, zone, arg) / ('press', zone) for the goal checks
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
            on_box.discard(arg)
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
                if c in on_box:
                    # the hole zone's desk carries the 8 cm box: a cube there stands on the box top, and the
                    # arm cannot reach a second level up there (IK: level 2 only within 22 cm, level 3 never)
                    other = [z for z in ZONES if z not in world.holes]
                    return (f'{tag}: {cur} has the hole box; a cube there stands too high to stack on. '
                            f'Build the stack in another zone: take the {c} cube to {other[0] if other else "another zone"} '
                            f'first (pick {c}, goto, place_on zone_N), or use a bottom cube that is not in {cur}.')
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
                if cur in world.holes and getattr(world, 'on_box', None) is not None and world.box_zones_known:
                    on_box.add(holding)
            events.append(('place', holding, cur, arg))
            holding = None
        elif skill == 'press_button':
            events.append(('press', cur))
            if cur not in world.buttons:
                return f'{tag}: there is no button in {cur}.' + \
                    (f' The button is in {sorted(world.buttons)[0]}.' if world.buttons else ' There is no button at all.')
        elif skill == 'say' and not arg:
            return f'{tag}: say needs a text.'
        history.append(dict(covered))
    if plan[-1]['skill'] != 'done':
        return 'The plan must end with done.'
    if holding:
        return f'The plan ends while still holding the {holding} cube. Add a place_on step.'
    if command:
        acts = parse_actions(command, world)
        return (check_stack_goals(parse_stack_goals(command), world, covered, history)
                or check_move_goals(parse_move_goals(command, world), events)
                or (check_actions(acts, events, history) if acts else None))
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
                     "next_to:<picture>"                          put the held cube down in the zone of that picture
                                                                  ("next to the horse" = on the horse's zone desk), e.g. "next_to:horse"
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
   Stacks of 3: "stack X on Y on Z" means Z is the bottom, Y in the middle, X on top.
   "stack (all cubes) A then B then C" / "tower A B C" / "stack A, B, C": the FIRST colour A is the BOTTOM:
   pick B, place_on cube_A, then pick C, place_on cube_B. Build the stack where the bottom cube is: never move
   the bottom cube.
   "all cubes" = every cube in WORLD. Never place on a cube that already has a cube on top, and never pick a
   cube that has a cube on top (stack=red<blue in WORLD means blue is on top of red).
   To move a cube that has a cube on top (also one your own plan stacked earlier): first pick the top cube and
   place_on zone_N of the zone you are in, then pick the cube below.
   A cube listed as "Standing ON the hole box" is too high to stack on. If it has to be the bottom of a stack,
   first move it to another zone (pick it, goto zone_N, place_on zone_N), then stack there.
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

Example 2 (same WORLD, robot in zone_1). COMMAND: stack all cubes blue then green then red
Answer:
{"plan": [{"skill": "goto", "arg": "zone_1"}, {"skill": "pick", "arg": "green"}, {"skill": "goto", "arg": "zone_3"}, {"skill": "place_on", "arg": "cube_blue"}, {"skill": "goto", "arg": "zone_2"}, {"skill": "pick", "arg": "red"}, {"skill": "goto", "arg": "zone_3"}, {"skill": "place_on", "arg": "cube_green"}, {"skill": "done", "arg": ""}], "say": "I will build a tower: blue at the bottom, then green, then red.", "feasible": true}
"""


# Short prompt for a planner model FINE-TUNED on our task (scripts/make_planner_dataset.py): it has learned the
# rules, so it gets no rule text and no examples (~250 tokens instead of ~2500 = several times faster to read).
# The training data contains exactly this text: change it -> retrain.
SYSTEM_COMPACT = ('You are the task planner of a mobile robot with one arm. Steps: "goto zone_1|zone_2|zone_3|home", '
                  '"pick red|green|blue", "place_on cube_<colour>|hole|next_to:<picture>|zone_N", "press_button", '
                  '"done". Reply with ONLY one JSON object: {"plan": ["goto zone_2", "pick red", ..., "done"], '
                  '"say": "<one short sentence>"}. If the command needs something that is not in WORLD: '
                  '{"plan": [], "say": "<reason>"}.')


def short_steps(plan):
    """[{'skill': 'goto', 'arg': 'zone_2'}, ...] -> ['goto zone_2', ...]: a third of the tokens, so a third of the
    writing time (qwen3:4b writes ~8 tokens/s on the robot and a step in the long form is ~12 tokens)."""
    return [(s['skill'] + ' ' + s['arg']).strip() for s in plan]


def example_text(e):
    from demo_mission import planner_examples as pe
    w = WorldIndex(pe.world_json(e['world']))
    ans = {'plan': pe.steps_of(e), 'say': e['say'], 'feasible': True}
    return (f'WORLD:\n{w.summary()}\nRobot is in: {e["robot"]}\nCOMMAND: {e["command"]}\n'
            f'Answer:\n{json.dumps(ans)}')


def user_prompt(command, world, robot_zone, n_examples=3, hints=()):
    """The command with the worked examples that match it best (planner_examples.py) in front."""
    from demo_mission import planner_examples as pe
    ex = pe.pick_examples(command, world, n_examples) if n_examples else []
    head = ''
    if ex:
        head = ('More examples (their WORLD is NOT yours):\n\n' + '\n\n'.join(example_text(e) for e in ex)
                + '\n\nNow your task. Use ONLY this WORLD:\n')
    tail = ''
    if hints:
        tail = '\nAvoid these mistakes from earlier attempts: ' + ' | '.join(hints) + '\n'
    plain = resolve_pronouns(command)
    same = f' (= {plain})' if re.search(r'\b(it|that)\b', command.lower()) and plain != _cube_text(command) else ''
    return (f'{head}WORLD:\n{world.summary()}\nRobot is in: {robot_zone or "home"}\n'
            f'COMMAND: {command}{same}\n{tail}Answer:')


# =============================== backends ===============================
class OllamaBackend:
    name = 'ollama'

    def __init__(self, url='http://localhost:11434', model='qwen2.5:3b', timeout=90.0, keep_alive='2m',
                 prompt_style='full'):
        self.url, self.model, self.timeout, self.keep_alive = url.rstrip('/'), model, timeout, keep_alive
        self.prompt_style = prompt_style   # 'compact' = for the fine-tuned model (SYSTEM_COMPACT, no examples)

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
            # project rule (docs/DEVELOPMENT_LOG.md): num_gpu 99 or ollama spills half the layers to the CPU under RAM pressure
            'options': {'num_gpu': 99, 'num_ctx': 4096, 'temperature': 0,
                        'num_predict': 512}})['message']['content']

    def warmup(self):
        """Load the model into RAM so the first real plan is fast."""
        self._post('/api/generate', {'model': self.model, 'prompt': '', 'keep_alive': self.keep_alive,
                                     'format': 'json',
                                     'options': {'num_gpu': 99, 'num_ctx': 4096, 'temperature': 0}})


class GeminiBackend:
    name = 'gemini'

    def __init__(self, model='gemini-3.5-flash-lite', timeout=30.0, fallback_models=()):
        self.models = [model] + [m for m in fallback_models if m and m != model]
        for m in self.models:
            if 'flash' not in m:
                raise ValueError(f'{m}: only Gemini Flash models are allowed (project rule)')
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
        err = None
        for m in self.models:   # 503 "high demand" / 429 quota on one model -> try the next Flash model
            try:
                r = self._client.models.generate_content(
                    model=m, contents=contents,
                    config=types.GenerateContentConfig(system_instruction=system, temperature=0,
                                                       response_mime_type='application/json'))
                return r.text or ''
            except Exception as e:  # noqa: BLE001
                err = e
        raise err


# =============================== planner core ===============================
class Planner:
    def __init__(self, backends, max_retries=2, log=print, backend_budget_s=120.0, rounds=2, n_examples=3,
                 rules_fallback=True):
        self.backends, self.max_retries, self.log = backends, max_retries, log
        self.backend_budget_s = backend_budget_s   # no more retries on a backend after this much time
        self.rules_fallback = rules_fallback   # last resort: plan from the command rules (rule_plan)
        self.rounds = rounds          # passes over all backends (2nd pass gets the earlier errors as hints)
        self.n_examples = n_examples  # worked examples from planner_examples.py put in front of the command

    def plan(self, command, world_json, robot_zone=None):
        """Returns (ok, result_dict). result_dict always has 'plan' and 'say'."""
        t0 = time.time()
        world = WorldIndex(world_json)
        if robot_zone not in GOTO_TARGETS:
            robot_zone = None
        # Rules first: something the command names is not in the arena -> no LLM needed (and no LLM can
        # talk itself into using a different cube/picture instead).
        missing = missing_things(command, world)
        if missing:
            what = ' and no '.join(missing)
            self.log(f'[rules] infeasible: no {what}')
            return False, {'plan': [], 'say': f'I cannot do that: there is no {what} in the arena.',
                           'error': 'infeasible', 'backend': 'rules', 'latency_s': round(time.time() - t0, 2)}
        # cubes named by place ("the cube at the cat") -> by colour, for the LLMs, the checks and the rules alike
        empty = []
        resolved = resolve_refs(command, world, empty)
        if empty:                      # "the cube at the horse" but that desk has no cube
            self.log(f'[rules] infeasible: no {empty[0]}')
            return False, {'plan': [], 'say': f'I cannot do that: there is no {" and no ".join(empty)}.',
                           'error': 'infeasible', 'backend': 'rules', 'latency_s': round(time.time() - t0, 2)}
        if resolved != _norm_cmd(command):
            self.log(f'[rules] command read as: {resolved}')
            command = resolved
        errors, hints = [], []
        for rnd in range(self.rounds):
            for be in self.backends:
                av = be.available()
                if av is not True:
                    errors.append(f'{be.name}: {av}')
                    self.log(f'[{be.name}] skipped: {av}')
                    continue
                compact = getattr(be, 'prompt_style', 'full') == 'compact'
                msgs = [{'role': 'system', 'content': SYSTEM_COMPACT if compact else SYSTEM_PROMPT},
                        {'role': 'user', 'content': user_prompt(command, world, robot_zone,
                                                                0 if compact else self.n_examples,
                                                                () if compact else (hints[-2:] if rnd else ()))}]
                tb = time.time()
                # the fine-tuned model is not helped by being told its mistake (exam 2026-12-11: 6 tries, 38 s, on its
                # one failure): one retry, then the command rules write the plan
                for attempt in range((1 if compact else self.max_retries) + 1):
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
                    self.log(f'[{be.name}] round {rnd + 1} attempt {attempt + 1} ({time.time() - ta:.1f}s): '
                             f'{text.strip()[:500]}')
                    try:
                        steps, say, feasible = parse_llm_output(text)
                    except Exception as e:  # noqa: BLE001
                        err = f'Your reply is not valid JSON in the required format ({e}).'
                    else:
                        if not steps:
                            # Everything the command names IS in WORLD (checked above), so "infeasible" /
                            # an empty plan is the model giving up (hardware 12-08: Gemini did on
                            # "stack blue on red then put red next to apple"). Tell it so and retry.
                            err = ('The task IS feasible: every cube, picture, hole and button the command names '
                                   'is in WORLD. A cube with another cube on top can be moved after you pick the '
                                   'top cube and place_on the zone you are in. Reply with the full plan.')
                        else:
                            plan, notes = normalize_and_repair(steps, world, robot_zone)
                            err = validate_plan(plan, world, robot_zone, command)
                            if err is None:
                                if notes:
                                    self.log(f'[{be.name}] repaired: ' + '; '.join(notes))
                                return True, {'plan': plan, 'say': say or 'Starting the task.', 'backend': be.name, 'resolved': resolved,
                                              'attempts': attempt + 1, 'round': rnd + 1, 'notes': notes,
                                              'latency_s': round(time.time() - t0, 2)}
                    self.log(f'[{be.name}] invalid: {err}')
                    errors.append(f'{be.name}#{attempt + 1}: {err}')
                    if err not in hints:
                        hints.append(err)
                    msgs += [{'role': 'assistant', 'content': text},
                             {'role': 'user', 'content': f'That plan is invalid: {err}\n'
                                                         f'Reply with the full corrected JSON object.'}]
            # every LLM attempt of this round failed: the rules write the plan if they understand the
            # command (before a slow second LLM round)
            if self.rules_fallback:
                plan, why = rule_plan(command, world, robot_zone)
                if plan:
                    self.log('[rules] all LLM attempts failed; plan written by the command rules')
                    return True, {'plan': plan, 'say': 'Okay, I know what to do.', 'backend': 'rules', 'attempts': 0, 'resolved': resolved,
                                  'notes': ['LLM failed: ' + '; '.join(errors[-2:])],
                                  'latency_s': round(time.time() - t0, 2)}
                if rnd == 0:
                    self.log(f'[rules] no rule plan: {why}')
        return False, {'plan': [], 'say': 'Sorry, I could not make a plan for that command.',
                       'error': '; '.join(errors[-6:]) or 'no backend', 'latency_s': round(time.time() - t0, 2)}


def make_backends(order, ollama_url='http://localhost:11434', ollama_model='qwen2.5:3b', ollama_timeout=90.0,
                  gemini_model='gemini-3.5-flash-lite', gemini_timeout=30.0,
                  gemini_fallback_models=('gemini-3.5-flash', 'gemini-3.1-flash-lite'), ollama_prompt_style='full'):
    out = []
    for name in order:
        if name in ('', 'none', 'rules'):       # no LLM at all: the command rules write every plan (tests, emergencies)
            continue
        if name == 'ollama':
            out.append(OllamaBackend(ollama_url, ollama_model, ollama_timeout, prompt_style=ollama_prompt_style))
        elif name == 'gemini':
            out.append(GeminiBackend(gemini_model, gemini_timeout, gemini_fallback_models))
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
                float(p('gemini_timeout', 30.0).value),
                list(p('gemini_fallback_models', ['gemini-3.5-flash', 'gemini-3.1-flash-lite']).value),
                p('ollama_prompt_style', 'full').value),
                max_retries=int(p('max_retries', 2).value),
                log=lambda s: self.get_logger().info(s),
                backend_budget_s=float(p('backend_budget_s', 120.0).value))
            self.create_service(SetString, '/llm_planner/plan', self.plan_cb)
            # default False: loading the model takes ~2 GB of shared RAM while Nav2/YOLO run
            if p('warmup', False).value:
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

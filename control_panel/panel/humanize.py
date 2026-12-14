"""Plain-English wording for robot plan steps and ROS log lines.

Pure module: no I/O, never raises on odd input (falls back to the raw text).
"""
import json
import re

_IDLE_STATES = ('', 'IDLE', 'LISTENING')
_SKILLS = ('goto', 'pick', 'place_on', 'press_button', 'scan_zone', 'done')


def _s(x):
    return '' if x is None else str(x)


def _zone(name):
    return _s(name).replace('_', ' ')


def _cube(name):
    name = _s(name)
    if name.startswith('cube_'):
        name = name[5:]
    return name


# --------------------------------------------------------------------------
# plan steps
# --------------------------------------------------------------------------

def step_title(skill, arg):
    """'goto','zone_2' -> 'Drive to zone 2'."""
    try:
        skill, arg = _s(skill).strip(), _s(arg).strip()
        if skill == 'goto':
            if arg == 'home':
                return 'Drive back to the start'
            return 'Drive to ' + _zone(arg)
        if skill == 'pick':
            return 'Pick up the %s cube' % _cube(arg)
        if skill == 'place_on':
            if arg == 'hole':
                return 'Drop it in the hole'
            if arg.startswith('next_to:'):
                return 'Put it next to the %s picture' % arg[len('next_to:'):]
            if arg.startswith('zone_'):
                return 'Put it down in ' + _zone(arg)
            if arg.startswith('cube_'):
                return 'Put it on the %s cube' % _cube(arg)
            return 'Put it on ' + _zone(arg)
        if skill == 'press_button':
            return 'Press the button'
        if skill == 'scan_zone':
            return 'Look around the zone'
        if skill == 'done':
            return 'Finish up'
        return (skill + ' ' + arg).strip()
    except Exception:
        return _s(skill)


def _split_item(item):
    """Plan item (dict or 'goto zone_2' / 'goto(zone_2)') -> (skill, arg)."""
    if isinstance(item, dict):
        return _s(item.get('skill')), _s(item.get('arg'))
    text = _s(item).strip()
    m = re.match(r'^(\w+)\((.*)\)$', text)
    if m:
        return m.group(1), m.group(2).strip()
    parts = text.split(None, 1)
    if not parts:
        return '', ''
    return parts[0], (parts[1] if len(parts) > 1 else '')


def _plan(mission):
    plan = mission.get('plan') if isinstance(mission, dict) else None
    return plan if isinstance(plan, (list, tuple)) else []


def _int(v, default=0):
    try:
        return int(v)
    except Exception:
        return default


def steps(mission):
    """Plan as a list of {"n","title","detail","state"} for the panel."""
    try:
        if not isinstance(mission, dict):
            return []
        state = _s(mission.get('state')).upper()
        plan = _plan(mission)
        if state in _IDLE_STATES or not plan:
            return []
        cur = _int(mission.get('step'))
        detail = _s(mission.get('detail'))
        out = []
        for i, item in enumerate(plan):
            n = i + 1
            if state == 'DONE':
                st = 'done'
            elif state == 'FAILED':
                idx = min(max(cur, 1), len(plan))
                st = 'done' if n < idx else ('failed' if n == idx else 'next')
            else:
                st = 'done' if n < cur else ('now' if n == cur else 'next')
            skill, arg = _split_item(item)
            out.append({'n': n, 'title': step_title(skill, arg),
                        'detail': detail if st in ('now', 'failed') else '',
                        'state': st})
        return out
    except Exception:
        return []


_GERUND = (
    ('Drive', 'Driving'), ('Pick up', 'Picking up'), ('Put', 'Putting'),
    ('Drop', 'Dropping'), ('Press', 'Pressing'), ('Look', 'Looking'),
    ('Finish', 'Finishing'),
)


def _gerund(title):
    for lead, ing in _GERUND:
        if title.startswith(lead):
            return ing + title[len(lead):]
    return title


def _current_title(mission):
    plan = _plan(mission)
    step = _int(mission.get('step'))
    if 1 <= step <= len(plan):
        return step_title(*_split_item(plan[step - 1]))
    cur = _s(mission.get('current')).strip()
    if cur:
        return step_title(*_split_item(cur))
    return ''


def caption(mission, said):
    """(headline, sub-line) describing what the robot is doing right now."""
    try:
        if not isinstance(mission, dict):
            return ('Ready', 'Waiting for a command')
        state = _s(mission.get('state')).upper()
        command = _s(mission.get('command')).strip()
        detail = _s(mission.get('detail')).strip()
        said = _s(said).strip()
        if state in _IDLE_STATES:
            return ('Ready', 'Waiting for a command')
        if state == 'DONE':
            return ('Mission complete', command)
        if state == 'FAILED':
            return ('Mission failed', detail or command)
        if state == 'CANCELLED':
            return ('Mission cancelled', command)
        if state == 'EXPLORING':
            return ('Exploring the arena', said or command)
        if state == 'PLANNING':
            return ('Working out a plan', said or command)
        title = _current_title(mission)
        if not title:
            return (state.capitalize(), said or command)
        head = _gerund(title)
        if command:
            # lowercase the first letter only when the word is not an acronym ("ROS ...") or "I ..."
            keep = (len(command) > 1 and command[1].isupper()) or                 (command[0] == 'I' and (len(command) == 1 or command[1] in " '"))
            first = command[0] if keep else command[0].lower()
            head += ' to ' + first + command[1:]
        n = _int(mission.get('n_steps')) or len(_plan(mission))
        step = _int(mission.get('step'))
        in_range = bool(n) and 1 <= step <= n
        sub = said or ('Step %d of %d: %s' % (step, n, title) if in_range else (command or title))
        return (head, sub)
    except Exception:
        return ('Ready', 'Waiting for a command')


# --------------------------------------------------------------------------
# log lines
# --------------------------------------------------------------------------

def _res(human, level='info'):
    return {'human': human, 'level': level}


_RESULT = re.compile(r'^(\w+)\((.*?)\)\s*->\s*ok=(True|False)\s*\(([\d.]+)s\)\s*(.*)$', re.S)
_FAILED = re.compile(r'^(\w+)\((.*?)\) failed:\s*(.*?)(?:\s*->\s*re-stack (\d+)/(\d+))?\s*$', re.S)
_STACK = re.compile(r'(\w+) is not on \w+ \(\1 seen ([\d.]+) cm from the (\w+) cube\)')
_STATE = re.compile(r'^\[([A-Z_]+)\]\s*(.*)$', re.S)
_PLANNER = re.compile(r'^(?:\[ollama\] round \d+ attempt \d+ |planner )\(([\d.]+)s(?:, ok=(True|False))?\):\s*(.*)$', re.S)


def _count_plan(blob):
    try:
        data = json.loads(blob)
        if isinstance(data, dict) and isinstance(data.get('plan'), list):
            return len(data['plan'])
    except Exception:
        pass
    n = len(re.findall(r'"skill"\s*:', blob))
    if n:
        return n
    return len(re.findall(r'"(?:%s)\b[^"]*"\s*[,\]}]' % '|'.join(_SKILLS), blob))


def _skill_result(skill, arg, ok, secs, rest):
    if ok:
        if skill == 'goto':
            where = 'the start' if arg == 'home' else _zone(arg)
            m = re.search(r'dock:\s*([\d.]+) cm', rest)
            tail = ', parked %s cm off' % m.group(1) if m else ''
            return _res('Reached %s in %s s%s' % (where, secs, tail))
        if skill == 'pick':
            m = re.search(r'moved ([\d.]+) cm', rest)
            tail = ' (lined up %s cm)' % m.group(1) if m else ''
            return _res('Picked up %s in %s s%s' % (_cube(arg), secs, tail))
        if skill == 'place_on':
            m = re.match(r'placed (\w+) on (\w+)', rest)
            what = _cube(m.group(1)) if m else 'it'
            if arg == 'hole':
                return _res('Dropped %s in the hole in %s s' % (what, secs))
            if arg.startswith('next_to:'):
                return _res('Placed %s next to the %s picture in %s s' % (what, arg[len('next_to:'):], secs))
            if arg.startswith('zone_'):
                return _res('Put %s down in %s in %s s' % (what, _zone(arg), secs))
            if arg.startswith('cube_'):
                target = 'the %s cube' % _cube(arg)
            else:
                target = _zone(arg)
            return _res('Placed %s on %s in %s s' % (what, target, secs))
        if skill == 'press_button':
            return _res('Pressed the button in %s s' % secs)
        if skill == 'scan_zone':
            zm = re.match(r'(zone_\d+|home):\s*([^;]*)', rest)
            zone = _zone(zm.group(1)) if zm else 'the zone'
            found = re.findall(r'(\w+)@\(', zm.group(2)) if zm else []
            if found:
                names = ', '.join('the %s cube' % _cube(f) if f.startswith('cube_') else f.replace('_', ' ') for f in found)
                return _res('Looked around %s in %s s: saw %s' % (zone, secs, names))
            return _res('Looked around %s in %s s: no cubes' % (zone, secs))
        return _res('%s done in %s s' % (step_title(skill, arg), secs))
    # failed
    sm = _STACK.search(rest)
    if sm:
        return _res('Stack did not hold: %s is %s cm from the %s cube'
                    % (sm.group(1), sm.group(2), sm.group(3)), 'warn')
    return _res('Failed: %s (%s)' % (step_title(skill, arg), rest.strip() or 'no details'), 'warn')


def line(src, text):
    """One ROS log line -> {"human": str, "level": "info"|"warn"|"error"}."""
    raw = _s(text)
    try:
        t = raw.strip()
        m = _RESULT.match(t)
        if m:
            return _skill_result(m.group(1), m.group(2).strip(), m.group(3) == 'True',
                                 m.group(4), m.group(5))
        m = _FAILED.match(t)
        if m:
            sm = _STACK.search(m.group(3))
            if sm:
                msg = 'Stack did not hold: %s is %s cm from the %s cube' % sm.groups()
            else:
                msg = 'Failed: %s (%s)' % (step_title(m.group(1), m.group(2)), m.group(3))
            if m.group(4):
                msg += ' - retry %s of %s' % (m.group(4), m.group(5))
            return _res(msg, 'warn')
        m = _PLANNER.match(t)
        if m:
            if m.group(2) == 'False':
                return _res('Planner failed after %s s' % m.group(1), 'warn')
            n = _count_plan(m.group(3))
            if n:
                return _res('Planned %d step%s in %s s' % (n, '' if n == 1 else 's', m.group(1)))
            return _res('Planner answered in %s s but gave no usable plan' % m.group(1), 'warn')
        m = _STATE.match(t)
        if m:
            st, rest = m.group(1), m.group(2).strip()
            if st == 'DONE':
                return _res('Mission complete')
            if st == 'IDLE':
                return _res('Ready')
            if st == 'EXPLORING':
                return _res('Exploring the arena')
            if st == 'PLANNING':
                return _res('Working out a plan')
            if st == 'EXECUTING':
                return _res('Carrying out the plan: ' + rest if rest else 'Carrying out the plan')
            if st == 'FAILED':
                return _res('Mission failed: ' + rest if rest else 'Mission failed', 'error')
            if st == 'CANCELLED':
                return _res('Mission cancelled', 'warn')
        if t.startswith('SAY:'):
            return _res('Robot says: ' + t[4:].strip())
        if t.startswith('mission_manager ready'):
            return _res('Mission layer is ready')
    except Exception:
        pass
    return _res(raw)

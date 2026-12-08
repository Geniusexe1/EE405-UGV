"""Worked examples for the planner LLM (few-shot). ADD NEW TRICKY COMMANDS HERE.

The planner prompt cannot hold all of them (qwen2.5:3b runs with num_ctx 4096), so for every command the
`pick_examples()` below chooses the few whose tags match it best and they are put in front of the command.

Each example: tags (what kind of command it is), the world it runs in (a key of WORLDS), where the robot is,
the command, the plan as "skill arg" strings and the sentence to say.
test_plan_validator.py checks every example against the plan validator, so a wrong example fails the tests.

The example worlds use pictures (tree, car, boat) that are NOT arena pictures on purpose: the model must read
zones from the WORLD it is given, not copy them from an example.
"""
import re

# zone -> (picture, [cubes bottom..top stacks as lists], hole, button)
WORLDS = {
    'A': {'zone_1': ('tree', [['green']], False, True),
          'zone_2': ('car', [['red']], True, False),
          'zone_3': ('boat', [['blue']], False, False)},
    # blue already stacked on red
    'B': {'zone_1': ('tree', [], False, True),
          'zone_2': ('car', [['red', 'blue']], False, False),
          'zone_3': ('boat', [['green']], True, False)},
    # full tower green < red < blue, all in zone 3
    'C': {'zone_1': ('tree', [], True, False),
          'zone_2': ('car', [], False, True),
          'zone_3': ('boat', [['green', 'red', 'blue']], False, False)},
    # two loose cubes in one zone
    'D': {'zone_1': ('tree', [['red'], ['blue']], False, False),
          'zone_2': ('car', [], True, True),
          'zone_3': ('boat', [['green']], False, False)},
}


def world_json(key):
    """World-model JSON (as /world_model/items) for an example world (a WORLDS key, or a dict like its values)."""
    items = []
    spec = WORLDS[key] if isinstance(key, str) else key
    for zi, (zone, (pic, stacks, hole, button)) in enumerate(sorted(spec.items())):
        items.append({'label': f'pic_{pic}', 'zone': zone, 'x': float(zi), 'y': 1.0, 'z': 0.3})
        for si, stack in enumerate(stacks):
            for level, colour in enumerate(stack):
                items.append({'label': f'cube_{colour}', 'zone': zone, 'x': float(zi) + 0.1 * si, 'y': 0.0,
                              'z': 0.015 + 0.03 * level})
        if hole:
            items.append({'label': 'hole', 'zone': zone, 'x': float(zi), 'y': 0.5, 'z': 0.0})
        if button:
            items.append({'label': 'button', 'zone': zone, 'x': float(zi), 'y': -0.5, 'z': 0.0})
    return {'items': items}


EXAMPLES = [
    # ---- taking stacks apart ----
    {'tags': ['stack', 'unstack', 'next_to'], 'world': 'A', 'robot': 'zone_1',
     'command': 'stack blue on red then put red next to the tree',
     'plan': ['goto zone_3', 'pick blue', 'goto zone_2', 'place_on cube_red',
              'pick blue', 'place_on zone_2', 'pick red', 'goto zone_1', 'place_on next_to:tree', 'done'],
     'say': 'I will stack blue on red, take blue off again and bring red to the tree.'},
    {'tags': ['unstack', 'zone'], 'world': 'B', 'robot': 'zone_3',
     'command': 'move the red cube to zone 3',
     'plan': ['goto zone_2', 'pick blue', 'place_on zone_2', 'pick red', 'goto zone_3', 'place_on zone_3', 'done'],
     'say': 'Blue is on top of red, so I take blue off first, then move red to zone 3.'},
    {'tags': ['unstack', 'apart'], 'world': 'C', 'robot': 'zone_1',
     'command': 'take the tower apart',
     'plan': ['goto zone_3', 'pick blue', 'place_on zone_3', 'pick red', 'place_on zone_3', 'done'],
     'say': 'I will take the cubes off the tower one by one.'},
    {'tags': ['unstack', 'stack', 'reorder'], 'world': 'B', 'robot': 'zone_2',
     'command': 'put red on top of blue',
     'plan': ['pick blue', 'place_on zone_2', 'pick red', 'place_on cube_blue', 'done'],
     'say': 'Blue is on red now, so I take it off and put red on blue.'},
    {'tags': ['unstack', 'hole'], 'world': 'C', 'robot': 'zone_3',
     'command': 'drop the green cube into the hole',
     'plan': ['pick blue', 'place_on zone_3', 'pick red', 'place_on zone_3', 'pick green', 'goto zone_1',
              'place_on hole', 'done'],
     'say': 'Green is at the bottom of the tower, so I clear it first and then drop it in the hole.'},
    # ---- swapping / several moves ----
    {'tags': ['swap'], 'world': 'A', 'robot': 'zone_2',
     'command': 'swap the red and the blue cube',
     'plan': ['pick red', 'goto zone_3', 'place_on zone_3', 'pick blue', 'goto zone_2', 'place_on zone_2', 'done'],
     'say': 'I will bring red to where blue is and blue to where red was.'},
    {'tags': ['next_to', 'multi'], 'world': 'A', 'robot': 'zone_3',
     'command': 'put blue next to the tree and green next to the car',
     'plan': ['pick blue', 'goto zone_1', 'place_on next_to:tree', 'pick green', 'goto zone_2',
              'place_on next_to:car', 'done'],
     'say': 'I will bring blue to the tree and green to the car.'},
    {'tags': ['all', 'next_to'], 'world': 'A', 'robot': 'zone_1',
     'command': 'bring all the cubes next to the boat',
     'plan': ['pick green', 'goto zone_3', 'place_on next_to:boat', 'goto zone_2', 'pick red', 'goto zone_3',
              'place_on next_to:boat', 'done'],
     'say': 'Blue is already at the boat, so I bring green and red there.'},
    {'tags': ['all', 'zone', 'multi'], 'world': 'D', 'robot': 'zone_2',
     'command': 'move every cube to zone 2',
     'plan': ['goto zone_1', 'pick red', 'goto zone_2', 'place_on zone_2', 'goto zone_1', 'pick blue',
              'goto zone_2', 'place_on zone_2', 'goto zone_3', 'pick green', 'goto zone_2', 'place_on zone_2', 'done'],
     'say': 'I will carry the cubes to zone 2 one at a time.'},
    # ---- hole / button ----
    {'tags': ['hole', 'button'], 'world': 'A', 'robot': 'zone_3',
     'command': 'press the button, then put the green cube in the hole',
     'plan': ['goto zone_1', 'press_button', 'pick green', 'goto zone_2', 'place_on hole', 'done'],
     'say': 'I will press the button first, then drop green into the hole.'},
    {'tags': ['button', 'stack', 'order'], 'world': 'D', 'robot': 'zone_1',
     'command': 'stack red on blue, press the button and then put green next to the tree',
     'plan': ['pick red', 'place_on cube_blue', 'goto zone_2', 'press_button', 'goto zone_3', 'pick green',
              'goto zone_1', 'place_on next_to:tree', 'done'],
     'say': 'I will stack red on blue, press the button and bring green to the tree.'},
    {'tags': ['hole', 'multi'], 'world': 'D', 'robot': 'zone_3',
     'command': 'throw the blue and the green cube into the hole',
     'plan': ['pick green', 'goto zone_2', 'place_on hole', 'goto zone_1', 'pick blue', 'goto zone_2',
              'place_on hole', 'done'],
     'say': 'I will drop green and blue into the hole one after the other.'},
    # ---- towers ----
    {'tags': ['stack', 'tower', 'all'], 'world': 'D', 'robot': 'zone_1',
     'command': 'build a tower with green at the bottom, then blue, then red',
     'plan': ['pick blue', 'goto zone_3', 'place_on cube_green', 'goto zone_1', 'pick red', 'goto zone_3',
              'place_on cube_blue', 'done'],
     'say': 'I will build the tower on green: blue on it, then red on top.'},
    {'tags': ['stack', 'next_to', 'order'], 'world': 'A', 'robot': 'zone_1',
     'command': 'put green on blue and then move red next to the tree',
     'plan': ['pick green', 'goto zone_3', 'place_on cube_blue', 'goto zone_2', 'pick red', 'goto zone_1',
              'place_on next_to:tree', 'done'],
     'say': 'I will stack green on blue and bring red to the tree.'},
    # ---- talking ----
    {'tags': ['say', 'home'], 'world': 'A', 'robot': 'zone_2',
     'command': 'say hello and go back home',
     'plan': ['say Hello!', 'goto home', 'done'],
     'say': 'Hello! I am going home.'},
]


def steps_of(example):
    out = []
    for s in example['plan']:
        skill, _, arg = s.partition(' ')
        out.append({'skill': skill, 'arg': arg})
    return out


def command_tags(command, world=None):
    """Tags of a user command (same vocabulary as EXAMPLES[i]['tags'])."""
    t = re.sub(r'\b(red|green|blue)\s+(button|switch)\b', 'button', command.lower())
    tags = set()
    cols = set(re.findall(r'\b(red|green|blue)\b', t))
    if re.search(r'\b(stack|tower|pile|on top of|onto)\b', t) or re.search(r'\b(red|green|blue)( cube| one)? on\b', t):
        tags.add('stack')
    if re.search(r'\b(tower|pile)\b', t):
        tags.add('tower')
    if re.search(r'\b(apart|unstack|take down|take off|dismantle|separate)\b', t):
        tags |= {'unstack', 'apart'}
    if re.search(r'\b(swap|switch|exchange|replace|trade)\b', t):
        tags.add('swap')
    if re.search(r'\bhole\b', t):
        tags.add('hole')
    if re.search(r'\bbutton\b', t):
        tags.add('button')
    if re.search(r'\b(next to|beside|near|by the|to the|at the)\b', t):
        tags.add('next_to')
    if re.search(r'\bzone[ _]?[123]\b', t):
        tags.add('zone')
    if re.search(r'\b(all|every|everything|each)\b', t):
        tags.add('all')
    if re.search(r'\b(say|tell|speak|greet)\b', t):
        tags.add('say')
    if re.search(r'\bhome\b', t):
        tags.add('home')
    if len(re.findall(r'\bthen\b|\band\b|,', t)) >= 1:
        tags.add('multi')
        tags.add('order')
    # a cube the command talks about has another cube on top of it right now
    on = getattr(world, 'on', None) or {}
    if any(c in on for c in cols) or ('all' in tags and on):
        tags.add('unstack')
    # "stack X on Y ... then move Y": the plan's own stack has to come apart again
    m = re.search(r'\b(red|green|blue)\b[^,;.]*?\bon(?: top of)?\b[^,;.]*?\b(red|green|blue)\b(.*)', t)
    if m and re.search(rf'\b{m.group(2)}\b', m.group(3)):
        tags.add('unstack')
    return tags


def pick_examples(command, world=None, n=3):
    """The n examples that match the command best (most shared tags; 'unstack' counts double)."""
    tags = command_tags(command, world)
    scored = []
    for i, e in enumerate(EXAMPLES):
        shared = tags & set(e['tags'])
        score = len(shared) + (1 if 'unstack' in shared else 0) - 0.2 * len(set(e['tags']) - tags)
        if shared:
            scored.append((-score, i))
    return [EXAMPLES[i] for _, i in sorted(scored)[:n]]

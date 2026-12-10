#!/usr/bin/env python3
"""Training data for fine-tuning the planner LLM (qwen3:4b) on OUR task. No robot, no GPU needed.

    python3 make_planner_dataset.py                    # ~/datasets/planner_ft/{train,val}.jsonl
    python3 make_planner_dataset.py --paraphrase       # first ask Gemini Flash for new phrasings (cached)
    python3 make_planner_dataset.py --n 6000 --seed 1

Every example = (compact system prompt, "WORLD ... COMMAND ...", the correct JSON plan):
  * WORLD: a random arena (3 of the 9 pictures, cubes loose / stacked / missing, hole, button, robot anywhere);
  * COMMAND: one of the command TEMPLATES below with colours / pictures / zones filled in, either in its
    canonical wording or in one of the paraphrases Gemini Flash wrote for that template (placeholders kept);
  * PLAN: written by the command rules (llm_planner.rule_plan) for the CANONICAL wording and checked by the plan
    validator, so the label is right even when the paraphrase is something the rules could not parse themselves.
The text the model sees is exactly what llm_planner.Planner sends with prompt_style='compact'.
Validation uses paraphrases the training set never contains.
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from demo_mission.llm_planner import (COLORS, PICTURE_NAMES, SYSTEM_COMPACT, Planner, WorldIndex, _norm_cmd,  # noqa: E402
                                      parse_actions, parse_llm_output, resolve_refs, short_steps, user_prompt,
                                      validate_plan)
from demo_mission.planner_examples import world_json  # noqa: E402

OUT = os.path.expanduser('~/datasets/planner_ft')
PARA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'planner_paraphrases.json')

# canonical wordings (the command rules understand every one); {A} {B} {C} colours, {P} {Q} pictures, {N} zone number
TEMPLATES = [
    'stack {A} on {B}',
    'put the {A} cube on top of the {B} cube',
    'stack {A} on {B} on {C}',
    'stack all cubes {A} then {B} then {C}',
    'build a tower with {A} at the bottom, then {B}, then {C}',
    'stack {A} on {B}, then put {C} on top',
    'put the {A} cube next to the {P}',
    'put {A} next to the {P} and {B} next to the {Q}',
    'move the {A} cube to zone {N}',
    'put the {A} cube in the hole',
    'put all cubes in the hole',
    'press the button',
    'press the red button twice',
    'swap the {A} and the {B} cube',
    'take the tower apart',
    'stack {A} on {B} then press the button',
    'press the button, then put the {A} cube in the hole',
    'stack {A} on {B} then put {B} next to the {P}',
    'put {A} next to the {P}, then stack {B} on {C}',
    'stack the cube at the {P} on the cube at the {Q}',
    'put the cube at the {P} in the hole and press the button',
    'bring all the cubes next to the {P}',
    'move every cube to zone {N}',
    'put {A} on {B} and then go home',
    'stack {A} on {B}, put {C} next to the {P} and press the button',
    'put the {A} cube in the hole, then stack {B} on {C}',
    'move the cube in zone {N} next to the {P}',
    'swap the {A} and {B} cubes then press the button',
    'put {A} next to the {P} then put it in the hole',
    'bring {A} to zone {N} and stack it on {B}',
    'stack the cube at the {P} on top of the cube at the {Q} then press the red button',
    'put the {A} cube on the {B} cube, then move {C} to zone {N}',
    # added 2026-12-11 after the first fine-tune: its one exam failure was "press the button then stack green on
    # blue" with the cubes already stacked the other way (NEW TEMPLATES GO AT THE END: paraphrases are keyed by index)
    'press the button then stack {A} on {B}',
    'press the button, then stack {A} on {B} and put {C} on top',
    'first press the button, then put {A} on {B}, then go home',
]
SLOTS = re.compile(r'\{([ABCPQN])\}')
OTHER_COLOURS = ['yellow', 'purple', 'orange', 'white', 'black', 'pink']


REJECTED = []      # labels thrown away by keeps_stacks (should stay empty: each one is a bug in the command rules)


def slots_of(t):
    return sorted(SLOTS.findall(t))


ORDER_STRICT = {2, 3, 4, 5}        # three-cube towers: a reworded order must be CONFIRMED by the command rules
_CHECK_WORLDS = [{'zone_1': ('horse', [['red']], False, True), 'zone_2': ('apple', [['green']], True, False),
                  'zone_3': ('cat', [['blue']], False, False)},
                 {'zone_1': ('horse', [['blue', 'red']], True, False), 'zone_2': ('apple', [], False, True),
                  'zone_3': ('cat', [['green']], False, False)}]


def same_meaning(ti, phrasing):
    """False when the command rules read the paraphrase differently from the canonical wording (Gemini turned
    "stack A on B on C" into "stack A on B and then add C"). A paraphrase the rules cannot read at all is kept
    (that is what the model is for), except for the tower templates."""
    for wspec in _CHECK_WORLDS:
        world = WorldIndex(world_json(wspec))
        for cols in (('red', 'green', 'blue'), ('blue', 'red', 'green')):
            vals = {'A': cols[0], 'B': cols[1], 'C': cols[2], 'P': 'horse', 'Q': 'cat', 'N': '2'}
            want = parse_actions(resolve_refs(TEMPLATES[ti].format(**vals), world), world)
            try:
                got = parse_actions(resolve_refs(phrasing.format(**vals), world), world)
            except Exception:  # noqa: BLE001
                return False
            if got is None:
                if ti in ORDER_STRICT:
                    return False
            elif got != want:
                return False
    return True


def random_world(rng):
    """(world json, spec) of a random arena, start-of-mission or mid-mission."""
    pics = rng.sample(PICTURE_NAMES, 3)
    cols = list(COLORS)
    rng.shuffle(cols)
    if rng.random() < 0.12:
        cols = cols[:rng.choice([1, 2])]                       # a cube is missing
    zones = {f'zone_{i + 1}': [] for i in range(3)}
    mode = rng.random()
    if mode < 0.55:                                            # one cube per desk (how every mission starts)
        zs = list(zones)
        rng.shuffle(zs)
        for c, z in zip(cols, zs):
            zones[z].append([c])
    elif mode < 0.8:                                           # a stack somewhere
        z = rng.choice(list(zones))
        k = rng.choice([2, 2, 3]) if len(cols) >= 3 else min(2, len(cols))
        zones[z].append(cols[:k])
        for c in cols[k:]:
            zones[rng.choice(list(zones))].append([c])
    else:                                                      # loose cubes anywhere
        for c in cols:
            zones[rng.choice(list(zones))].append([c])
    hole_zone = rng.choice(list(zones)) if rng.random() < 0.65 else None
    button_zone = rng.choice(list(zones)) if rng.random() < 0.85 else None
    spec = {z: (pics[i], zones[z], z == hole_zone, z == button_zone) for i, z in enumerate(sorted(zones))}
    wj = world_json(spec)
    if hole_zone and rng.random() < 0.5:                       # the robot knows that zone's cubes stand on the hole box
        for it in wj['items']:
            if it['label'].startswith('cube_'):
                it['on_box'] = it['zone'] == hole_zone
    return wj, spec


def fill(rng, template, world):
    """Slot values: mostly things that exist, sometimes something missing (-> infeasible label)."""
    present = [c for c in COLORS if world.cubes[c]]
    pool = present[:] if len(present) >= 1 else list(COLORS)
    rng.shuffle(pool)
    colours = pool + [c for c in COLORS if c not in pool]
    if rng.random() < 0.06:
        colours[rng.randrange(3)] = rng.choice(OTHER_COLOURS)
    pics = sorted(world.pics)
    rng.shuffle(pics)
    if rng.random() < 0.07 or len(pics) < 2:
        pics = [rng.choice([p for p in PICTURE_NAMES if p not in world.pics])] + pics
    vals = {'A': colours[0], 'B': colours[1], 'C': colours[2], 'P': pics[0], 'Q': pics[1 % len(pics)],
            'N': str(rng.randint(1, 3))}
    return vals


def keeps_stacks(acts, plan):
    """False when the plan takes a stack apart that the command asked for, without a later part of the command
    touching one of its two cubes (a label like that would teach the model to undo its own work)."""
    on, held = {}, None
    for s in plan:
        if s['skill'] == 'pick':
            held = s['arg']
            on = {lo: hi for lo, hi in on.items() if hi != held}
        elif s['skill'] == 'place_on':
            if s['arg'].startswith('cube_'):
                on[s['arg'][5:]] = held
            held = None
    for i, a in enumerate(acts or []):
        if a[0] == 'stack' and on.get(a[2]) != a[1]:
            later = {x for b in acts[i + 1:] for x in b[1:3] if b[0] in ('stack', 'move', 'hole', 'unstack')}
            if not later & {a[1], a[2]}:
                return False
    return True


def say_for(command, world, plan):
    acts = parse_actions(command, world) or []
    parts = []
    for a in acts:
        if a[0] == 'stack':
            parts.append(f'put {a[1]} on {a[2]}')
        elif a[0] == 'move':
            parts.append(f'bring {a[1]} to ' + (f'the {a[3][8:]}' if a[3].startswith('next_to:') else a[2].replace('_', ' ')))
        elif a[0] == 'hole':
            parts.append(f'drop {a[1]} into the hole')
        elif a[0] == 'unstack':
            parts.append(f'take {a[1]} off the stack')
        elif a[0] == 'home':
            parts.append('go home')
    n_press = sum(1 for a in acts if a[0] == 'press')
    if n_press:
        parts.append('press the button' + (f' {n_press} times' if n_press > 1 else ''))
    if not parts:
        return 'Okay, I will do that.'
    return 'I will ' + (', '.join(parts[:-1]) + ' and ' + parts[-1] if len(parts) > 1 else parts[0]) + '.'


def example(rng, planner, phrasings, split):
    ti = rng.randrange(len(TEMPLATES))
    canon = TEMPLATES[ti]
    wj, _ = random_world(rng)
    world = WorldIndex(wj)
    vals = fill(rng, canon, world)
    robot = rng.choice(['zone_1', 'zone_2', 'zone_3', 'home'])
    canon_text = canon.format(**vals)
    ok, res = planner.plan(canon_text, wj, robot)
    if ok:
        resolved = resolve_refs(canon_text, world)
        if validate_plan(res['plan'], world, robot, resolved) is not None:
            return None
        if not keeps_stacks(parse_actions(resolved, world), res['plan']):
            REJECTED.append(canon_text)
            return None
        target = {'plan': short_steps(res['plan']), 'say': say_for(resolved, world, res['plan'])}
        assert parse_llm_output(json.dumps(target))[0] == res['plan']      # the planner reads it back the same
    elif res.get('error') == 'infeasible':
        target = {'plan': [], 'say': res['say']}
    else:
        return None                                            # the rules have no plan for this world: skip
    options = phrasings.get(str(ti), {}).get(split, []) + ([canon] if split == 'train' else [])
    if not options:
        options = [canon]
    said = rng.choice(options).format(**vals)
    if rng.random() < 0.25:
        said = said[0].upper() + said[1:] + rng.choice(['', '.', '!', ' please', ', please.'])
    # exactly what Planner.plan hands to the model: place references resolved, otherwise the words as spoken
    shown = resolve_refs(said, world)
    shown = shown if shown != _norm_cmd(said) else said
    return {'messages': [{'role': 'system', 'content': SYSTEM_COMPACT},
                         {'role': 'user', 'content': user_prompt(shown, world, robot if robot != 'home' else None, 0)},
                         {'role': 'assistant', 'content': json.dumps(target)}],
            'template': ti, 'feasible': bool(target['plan'])}


def paraphrase(n_each=8):
    """Ask Gemini Flash to reword every template (placeholders untouched). Returns {template index: [phrasings]}."""
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ['API_KEY'], http_options=types.HttpOptions(timeout=60000))
    out = {}
    for start in range(0, len(TEMPLATES), 8):
        chunk = {str(i): TEMPLATES[i] for i in range(start, min(start + 8, len(TEMPLATES)))}
        prompt = (
            'These are command templates a person says to a small robot that moves coloured cubes between three '
            'zones. {A} {B} {C} stand for cube colours (red / green / blue), {P} {Q} for the name of a picture '
            'that marks a zone (horse, apple, ...), {N} for a zone number.\n'
            f'For EACH template write {n_each} different ways a person might say the same thing: casual, polite, '
            'short, wordy, spoken style, different verbs and word order. Rules: keep every placeholder exactly as '
            'written and use each the same number of times; do not add, drop or reorder the actions; never '
            'write an actual colour or picture name; "next to the {P}" means putting it in that picture\'s zone; '
            'in a tower list the first colour named is the bottom, so if you reorder a tower say clearly which is '
            'the bottom and which the top.\n'
            'Answer with one JSON object {"<index>": ["...", ...], ...}.\n\n' + json.dumps(chunk, indent=1))
        last = None
        for model in ('gemini-flash-lite-latest', 'gemini-3.1-flash-lite', 'gemini-3.5-flash-lite'):
            try:
                r = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.9, response_mime_type='application/json'))
                got = json.loads(r.text)
                break
            except Exception as e:  # noqa: BLE001
                last, got = e, None
        if got is None:
            print(f'  templates {start}..: Gemini failed ({str(last)[:80]}), skipped')
            continue
        for k, lst in got.items():
            if k not in chunk or not isinstance(lst, list):
                continue
            want = slots_of(chunk[k])
            keep = [s.strip() for s in lst if isinstance(s, str) and slots_of(s) == want
                    and not re.search(r'\b(red|green|blue)\b(?! button)', s.lower())
                    and not any(re.search(rf'\b{p}\b', s.lower()) for p in PICTURE_NAMES)]
            out[k] = sorted(set(keep))
        print(f'  templates {start}..{start + len(chunk) - 1}: {sum(len(out.get(k, [])) for k in chunk)} phrasings kept')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--n-val', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--paraphrase', action='store_true', help='(re)ask Gemini Flash for phrasings first')
    a = ap.parse_args()
    para = {}
    if os.path.exists(PARA_FILE):
        para = json.load(open(PARA_FILE))
    if a.paraphrase:
        new = paraphrase()
        for k, lst in new.items():
            para[k] = sorted(set(para.get(k, []) + lst))
        os.makedirs(os.path.dirname(PARA_FILE), exist_ok=True)
        json.dump(para, open(PARA_FILE, 'w'), indent=1)
    # per template: every 4th phrasing is held out for validation
    phr, dropped = {}, 0
    for k, lst in para.items():
        keep = [s for s in sorted(lst) if same_meaning(int(k), s)]
        dropped += len(lst) - len(keep)
        lst = keep
        phr[k] = {'val': lst[3::4], 'train': [s for i, s in enumerate(lst) if i % 4 != 3]}
    print(f'{dropped} phrasings dropped (the command rules read them differently from the canonical wording)')
    print(f'{len(TEMPLATES)} templates, {sum(len(v["train"]) for v in phr.values())} training phrasings, '
          f'{sum(len(v["val"]) for v in phr.values())} held out for validation')
    rng = random.Random(a.seed)
    planner = Planner([], log=lambda *_: None)                 # rules only: these are the labels
    os.makedirs(OUT, exist_ok=True)
    for split, n in (('train', a.n), ('val', a.n_val)):
        rows, tries = [], 0
        while len(rows) < n and tries < n * 6:
            tries += 1
            ex = example(rng, planner, phr, split)
            if ex is None:
                continue
            if not ex['feasible'] and sum(1 for r in rows if not r['feasible']) > 0.12 * n:
                continue                                       # at most ~12 % "cannot do that" examples
            rows.append(ex)
        with open(os.path.join(OUT, f'{split}.jsonl'), 'w') as f:
            for r in rows:
                f.write(json.dumps({'messages': r['messages']}) + '\n')
        feas = sum(r['feasible'] for r in rows)
        lens = [len(r['messages'][1]['content']) + len(r['messages'][2]['content']) for r in rows]
        print(f'{split}: {len(rows)} examples ({feas} with a plan, {len(rows) - feas} infeasible), '
              f'{len(set(r["template"] for r in rows))} templates used, mean {sum(lens) // max(len(lens), 1)} characters')
    print(f'{len(REJECTED)} labels rejected because the plan undid a stack it was asked to build' +
          (': e.g. ' + ' | '.join(REJECTED[:3]) if REJECTED else ''))
    print(f'written to {OUT}')


if __name__ == '__main__':
    main()

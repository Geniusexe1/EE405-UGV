"""Speech personas for tts_node: the sentence is rewritten before piper speaks it (the voice itself stays).

    ros2 param set /tts_node persona yo        (live)        mission.launch.py tts_persona:=yo   (at start)

plain     as written
yo        every sentence ends with "yo"
jamaican  patois-style wording ("Mi a go to zone 2, mon."); the accent is NOT available: piper has no such voice
pirate    "Arr, ...", "me hearties"
sassy     mild swearing sprinkled in (damn / freaking / hell); nothing stronger: it is spoken in front of graders
"""
import re

PERSONAS = ('plain', 'yo', 'jamaican', 'pirate', 'sassy')

_JAM = [(r"\bI am going\b", "mi a go"), (r"\bI will\b", "mi a go"), (r"\bI am\b", "mi"), (r"\bI cannot\b", "mi cyaan"),
        (r"\bI could not\b", "mi couldn't"), (r"\bI\b", "mi"), (r"\bmy\b", "mi"), (r"\bgoing to\b", "a go to"),
        (r"\bgoing back\b", "a go back"), (r"\bthe\b", "di"), (r"\bthat\b", "dat"), (r"\bthis\b", "dis"),
        (r"\bthere is no\b", "nuh"), (r"\bdid not\b", "neva"), (r"\bdo not\b", "nuh"), (r"\bnot\b", "nuh"),
        (r"\bLet me think\b", "Mek mi think"), (r"\bLet me\b", "Mek mi"), (r"\bOkay\b", "Yeah mon"),
        (r"\bTask complete\b", "Di work done, everyting irie"), (r"\bSorry\b", "Cho, sorry"),
        (r"\bthem\b", "dem"), (r"\bwith\b", "wid"), (r"\bthing\b", "ting"), (r"\blooking\b", "lookin"),
        (r"\bpicking\b", "pickin"), (r"\bplacing\b", "puttin"), (r"\bpressing\b", "pressin")]
_PIR = [(r"\bI am\b", "I be"), (r"\bI will\b", "I shall"), (r"\bmy\b", "me"), (r"\byou\b", "ye"), (r"\bOkay\b", "Aye aye"),
        (r"\bTask complete\b", "The deed be done, me hearties"), (r"\bthe start\b", "port"), (r"\bSorry\b", "Blimey"),
        (r"\bcube\b", "treasure cube"), (r"\bhole\b", "hold"), (r"\bis\b", "be"), (r"\bLet me think\b", "Let me consult the charts")]
_SASS_ADJ = ('damn', 'freaking', 'bloody')


def _sub(text, table):
    for pat, rep in table:
        def fix(m, rep=rep):
            return rep[:1].upper() + rep[1:] if m.group(0)[:1].isupper() else rep
        text = re.sub(pat, fix, text, flags=re.I)
    return text


def _sentences(text):
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if p]


def _end(sentence, tail):
    m = re.match(r'^(.*?)([.!?]*)$', sentence, flags=re.S)
    body, punct = m.group(1).rstrip(' ,;:'), m.group(2) or '.'
    return f'{body}, {tail}{punct}'


def style(text, persona, n=0):
    """text as the persona would say it. n = running count of utterances (varies the fillers)."""
    persona = (persona or 'plain').strip().lower()
    if persona not in PERSONAS or persona == 'plain' or not text.strip():
        return text
    s = _sentences(text)
    if persona == 'yo':
        return ' '.join(_end(x, 'yo') for x in s)
    if persona == 'jamaican':
        tails = ('mon', 'ya know', 'seen', 'mon')
        return ' '.join(_end(_sub(x, _JAM), tails[(n + i) % len(tails)]) for i, x in enumerate(s))
    if persona == 'pirate':
        out = [_sub(x, _PIR) for x in s]
        if not out[0].lower().startswith(('aye', 'arr')):
            out[0] = 'Arr, ' + (out[0] if out[0].startswith('I ') else out[0][:1].lower() + out[0][1:])
        return ' '.join(out)
    # sassy: an adjective before the nouns the robot talks about, and a sigh now and then
    adj = _SASS_ADJ[n % len(_SASS_ADJ)]
    out = re.sub(r'\b(the|a) ((?:red |green |blue )?(?:cube|button|hole|start|zone \d|plan))\b',
                 lambda m: f'{m.group(1)} {adj} {m.group(2)}', text, count=2, flags=re.I)
    if out == text:
        out = _end(s[0], 'damn it') + (' ' + ' '.join(s[1:]) if len(s) > 1 else '')
    if re.search(r'\b(missed|failed|did not|cannot|could not|sorry)\b', text, flags=re.I):
        out = 'Oh hell. ' + out
    return out

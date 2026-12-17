# Build a control panel on the PC for the EE405 robot

This guide is for whoever builds the panel on the user's laptop (written for a Claude session there).
The robot runs headless. The PC needs **no ROS**: everything goes over plain HTTP to a small bridge on the robot.

## What the user wants

One window on the laptop with simple buttons that can:

1. bring the whole robot software up, and take it down;
2. send any command to the robot (typed text; spoken is optional);
3. show what the robot is thinking (planner, vision and skill log lines, live);
4. show what it is trying to do right now (mission state, current step, the plan);
5. set the robot's position on the map;
6. stop it at any time (one big button);
7. play the robot's speech on the laptop.

**Keep the heavy work on the laptop.** The robot has 8 GB of RAM and, while it plans, only about 260 MB to
spare. The bridge on the robot uses 64 MB and under 1 % CPU when idle. Do not add anything else on the robot:
no web framework, no database, no video stream. Draw the map, keep log history, and do any rendering on the PC.

## The robot side (already built, do not rebuild it)

| | |
|---|---|
| Robot address | `10.249.39.150` on Wi-Fi on 2026-12-11. It changes with DHCP: on the robot `hostname -I`. Over the USB cable it is always `192.168.55.1`. |
| SSH | user `ubuntu` |
| Bridge | `~/ros2_ws/src/demo_mission/scripts/panel_bridge.py`, HTTP on port **8770** |
| Start the bridge | `ssh ubuntu@<robot> '~/ros2_ws/src/demo_mission/scripts/start_panel_bridge.sh'` (safe to repeat; prints the addresses and the token) |
| Stop the bridge | `ssh ubuntu@<robot> '~/ros2_ws/src/demo_mission/scripts/start_panel_bridge.sh stop'` |
| Token | every request needs it. It is in `~/panel_logs/token` on the robot and is printed by the start script. |
| Logs of what the bridge started | `~/panel_logs/nav.log`, `yolo.log`, `mission.log`, `ollama.log`, `bridge.log` on the robot |

The bridge does not start by itself after a reboot. The panel's "Connect" button should run the SSH start
command above (it needs the user's SSH key or password once) and read the token from its output.
If the user wants it at boot without SSH, this one line on the robot does it (the user's decision, not done yet):
`(crontab -l 2>/dev/null; echo "@reboot $HOME/ros2_ws/src/demo_mission/scripts/start_panel_bridge.sh") | crontab -`

**Status on 2026-12-11:** the read endpoints (`/status`, `/logs`, `/camera.jpg`, `/map.png`) were tested on
the robot. The endpoints that act (`/command`, `/stop`, `/initialpose`, `/up`, `/down`, `/skill`) are written
but have **not been run yet**. Test each one with the user watching the robot, `/stop` first.

## The API

Base URL `http://<robot>:8770`. Send the token as header `X-Panel-Token: <token>`, or as `?token=<token>`
(for image tags). Replies are JSON unless noted. CORS is open, so a local web page can call it directly.

### Read

**`GET /status`** — poll once a second. Example (shortened):
```json
{
  "battery_v": 11.8,
  "pose": {"x": 0.36, "y": 1.33, "yaw": 0.48},
  "mission": {"state": "EXECUTING", "command": "stack blue on red", "step": 3, "n_steps": 6,
              "current": "pick(blue)", "plan": [{"skill": "goto", "arg": "zone_2"}, "..."],
              "detail": "", "robot_zone": "zone_2", "t": 1796929228.7},
  "running": {
    "nav":     {"label": "navigation (also: motors, lidar, camera, arm start pose)", "ready": true, "started_by_panel": true},
    "yolo":    {"label": "cube detector", "ready": true, "started_by_panel": true},
    "mission": {"label": "mission layer (skills, world model, vision, planner, speech)", "ready": true, "started_by_panel": true},
    "ollama":  {"label": "planner model (ollama)", "ready": true, "loaded": ["team5-planner:latest"]}
  },
  "robot_said": "I will put blue on red.",
  "robot_heard": "stack blue on red",
  "world": [{"label": "cube_red", "zone": "zone_1", "x": 0.1, "y": 1.3, "z": 0.19}, "..."],
  "zones": {"home": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "zone_1": {"x": 0.247, "y": 1.326, "yaw": -3.139}, "...": {}},
  "map": {"resolution": 0.05, "origin": [-0.259, -1.93], "width": 49, "height": 77},
  "log_seq": 412
}
```
- `mission.state` is one of `IDLE`, `LISTENING`, `EXPLORING`, `PLANNING`, `EXECUTING`, `DONE`, `FAILED`,
  `CANCELLED`. Show it large. `current`, `step` / `n_steps` and `plan` are "what it is trying to do".
- `pose` is where the robot believes it is on the map (metres, radians). It is `null` until navigation runs,
  and it only updates while the robot moves.
- `battery_v`: show it and turn it red below 10.5 V. A full pack is 12.6 V. Below about 10 V the arm sags and
  the servos stop answering; several hours were lost to that.
- `running.<part>.ready` = that part is up. `started_by_panel` = the bridge started it, so the bridge can stop it.

**`GET /logs?after=<seq>`** — "what the robot is thinking". Returns the lines newer than `seq`
(start with 0, then pass the `seq` from the last reply). Poll once a second.
```json
{"seq": 418, "lines": [{"seq": 417, "t": 1796929230.1, "from": "llm_planner", "text": "[ollama] round 1 attempt 1 (7.2s): {...}"},
                       {"seq": 418, "t": 1796929231.0, "from": "robot says", "text": "I will put blue on red."}]}
```
`from` is `llm_planner` (the plan and why a plan was rejected), `mission_manager` (state changes),
`skill_server` (every skill call and its result), `vlm_detector` (what the camera recognised),
`world_model_node`, `asr_node`, `robot says`, or `panel`. Colour them by source. The bridge keeps the last
1500 lines only; keep the history on the PC.

**`GET /camera.jpg`** — one picture from the arm camera (640×360 JPEG, about 15 KB). Fetch it at most once or
twice a second, and only while the user has the camera view open: the robot subscribes to the camera only
while pictures are being asked for and drops it after 6 s of silence.

**`GET /map.png`** — the arena map (49×77 pixels, grey: white free, black wall). Fetch once, scale it up on the
PC. Pixel (px, py) counted from the top-left corresponds to
`x = origin[0] + px * resolution`, `y = origin[1] + (height - py) * resolution`. Draw the robot (`pose`),
the zones and the `world` items on it.

### Act

| Request | Body | What it does |
|---|---|---|
| `POST /up` | `{"what": "all"}` | Starts navigation, waits for it, then the cube detector, the planner model and the mission layer. About one minute. Watch `running` in `/status`. `what` can also be `nav`, `yolo`, `ollama`, `mission`. |
| `POST /down` | `{"what": "all"}` | Stops what the bridge started (like Ctrl+C), mission layer first. Parts started by hand in a terminal are not touched. |
| `POST /initialpose` | `{"zone": "home"}` or `{"x": 0.0, "y": 0.0, "yaw": 0.0}` | Tells the robot where it is on the map. Needed once after every bring-up. |
| `POST /mode` | `{"obstacle": true}` or `{"obstacle": false}` | The line-up and crawl switch, see "Line-up and crawl switch" below. Answers `{"ok": true, "obstacle_mode": false, "applied_live": true}`. |
| `POST /command` | `{"text": "stack blue on red"}` | Starts a mission. Answers 409 if the mission layer is not running. |
| `POST /stop` | none | Cancels the mission, stops the skills, zeroes the wheels. |
| `POST /skill` | `{"name": "goto", "arg": "zone_1"}` | One skill by hand. Blocks until the skill is done (up to 4 minutes); reply `{"ok": true, "message": "..."}`. |

Skills for `/skill`: `goto` (`zone_1`, `zone_2`, `zone_3`, `home`), `scan_zone` (`""`), `pick` (`red`, `green`,
`blue`), `place_on` (`cube_red`, `hole`, `next_to:horse`, `zone_2`), `press_button` (`""`), `arm_default` (`""`).

Things to know when wiring the buttons:

- **Stop** never moves the arm; a servo move already sent finishes. It does not shut the software down.
  Make it a big red button that is always visible, and send it without any confirmation dialog.
- **Bring-up order matters to the user, not to you:** after `up all` reports everything ready, the robot still
  needs its map position (`/initialpose`). The normal case is the robot standing on its start spot:
  `{"zone": "home"}`. Offer that as one button, plus clicking on the map: first click = position, drag or
  second click = heading.
- After a new position is set, `pose` in `/status` should jump to it within a second or two. If it does not,
  navigation is not up yet.
- The first plan after bring-up takes about 20 s longer, because the planner model loads.
- A typical mission runs 3 to 6 minutes. `mission.state` goes `EXPLORING` → `PLANNING` → `EXECUTING` →
  `DONE` or `FAILED`, and the robot drives home at the end either way.
- Example commands: `stack blue on red`, `put the green cube next to the horse`,
  `stack the cube at the cat on the cube at the apple then press the red button`, `put red in the hole`.

## Line-up and crawl switch (added 2026-12-17: please build this)

The robot has two ways of driving between the zones, and the user wants ONE toggle switch on the panel to
choose between them:

| Switch | `obstacle_mode` | What the robot does |
|---|---|---|
| **Careful** (line-up and crawl ON) | `true` | Stops ~50 cm before a narrow opening, lines up by lidar and crawls straight through at 10 cm/s. Slower, gets past an obstacle in the doorway. |
| **Fast** (line-up and crawl OFF) | `false` | Navigation drives between the zones by itself, no line-up and no crawl. Use it when no obstacle is placed in the doorway or between the zones. |

In BOTH positions the robot still remembers the one small obstacle and keeps it marked on its map; the switch only turns the line-up and crawl on or off. (The API field is called `obstacle_mode` for historical reasons.)

- **Read:** `GET /status` has a top-level field `"obstacle_mode": true|false`. Draw the switch from it at every
  poll, so the switch always shows what the robot really uses (also after the panel is restarted).
- **Write:** `POST /mode` with `{"obstacle": true}` or `{"obstacle": false}`. The answer has
  `"applied_live": true` when the running mission layer took it at once, `false` when the mission layer is not
  running (then it is used at its next start). Both are fine: the choice is saved on the robot and survives
  restarts of the mission layer, of the bridge and of the robot.
- Put the switch in the left column next to the start/stop buttons, labelled "Line-up and crawl", with the two
  ends named "Fast" and "Careful". Show a one-line note under it: "Fast: drives straight through.
  Careful: lines up and crawls through narrow openings."
- It may be flipped at any time, also during a mission; it takes effect from the robot's next drive. Do not
  ask for confirmation.
- If the request fails, put the switch back to what `/status` says.

## Suggested layout

- **Top bar:** connection state, battery, mission state in large letters, the red STOP button.
- **Left:** "Start everything" / "Stop everything", four status lights (navigation, cube detector, planner
  model, mission layer), "I am at the start spot" button.
- **Centre:** command box with Send, a few preset command buttons, then the plan as a numbered list with the
  current step highlighted.
- **Right:** the map with the robot, zones and cubes; under it the camera picture (off by default).
- **Bottom:** the thinking log, newest at the bottom, coloured by source, with a filter per source.

A single-file Python program (tkinter or a small local web page served by Python) is enough. Poll `/status`
and `/logs` once a second. Treat a failed request as "robot not reachable" and keep trying.

## Robot speech on the laptop (TTS)

The robot has no usable speaker, so its speech is played on the PC. The robot makes the audio; the PC only
downloads and plays it. This works whenever the mission layer is running.

**What the PC needs:** Python 3 and `pip install requests sounddevice numpy` (Linux also
`sudo apt install libportaudio2`). Nothing else. The laptop's default audio output is used.

**Ready-made client:** `demo_mission/scripts/pc_mic_client.py` from the repository, copied to the PC.
- `python pc_mic_client.py --robot <robot> --check` tests the connection (speech and microphone path).
- `python pc_mic_client.py --robot <robot> --play-tts` plays everything the robot says, and is also the
  push-to-talk microphone: Enter starts recording, Enter sends.

**Or build it into the panel** (better: one window). The speech endpoint is on port **8766**, not on the
bridge, and needs no token:

```
GET http://<robot>:8766/tts/latest?after=<seq>&wait=20
```
- Start with `after=-1`: it returns the most recent utterance, if any.
- `200`: the body is a WAV file. Header `X-TTS-Seq` is its number; header `X-TTS-Text` is the sentence,
  URL-encoded. Play the WAV, show the text, then ask again with `after=<that number>`.
- `204`: nothing new within `wait` seconds (maximum 30). Ask again with the same `after`.
- Run this loop in its own thread so the window stays responsive. Play utterances one after another.
- This endpoint sends no CORS headers: call it from Python, not from JavaScript in a browser page.

**Do not lose the first words (2026-12-17: commands arrived as "Apple to the horse and then ..."):**
open the microphone stream ONCE when the panel starts and keep it running into a ring buffer of the last
1 second. When the user presses "talk", the clip = that last second + everything until "send". Never open the
microphone on the button press: the first 0.3-1 s of speech is then missing. `pc_mic_client.py` does this
(class `Recorder`, `self.pre`). The robot also pads every clip with 0.5 s of silence and keeps the last 40
clips it received in `~/asr_debug/*.wav`, so a short transcript can be checked by ear.

**Speaking to the robot (optional):** record 16 kHz mono WAV on the PC and
`POST http://<robot>:8765/transcribe` with the WAV as the body. The robot transcribes it and starts the
mission with it; the reply is JSON with the recognised `text` and the `command` it sent. Add `?publish=0` to
only transcribe. `pc_mic_client.py` shows the recording details. This needs the mission layer started with
speech input, which the bridge's `up` does.

## Safety and limits

- The token is the only protection. Anyone on the same network with the token can start, stop and command
  the robot. Do not put the token in a file that gets shared or committed.
- The bridge only stops processes it started itself. If something was started in a terminal on the robot,
  stop it there.
- The panel cannot recover a robot that is physically stuck. The user should stay within reach of the
  robot's power switch for the first runs.
- Do not send `/up` twice in a row while the first is still starting: check `running` first.

# Panel v2: follow-ups and decisions

Copied from the build ledger on 2026-12-12 when the build finished. Open items for the first supervised run (Task 11) and later polish.

```
| T1 self | step 5 says robot copy is not a repo | conflict with commit discipline -> Ruling A |
| T1 self | test spawns stand-in "mission_manager" then force_stop('mission') | would ALSO kill the real robot mission stack if running -> Ruling B |
| T6 vs T7 | T6 WS emits "human" fields from humanize; T7 defines humanize after | order inverted -> Ruling C |
Ruling A: robot scripts live in robot_panel/robot/scripts/ (tests in robot/scripts/tests/), committed in this repo, deployed with pscp to ~/ros2_ws/src/demo_mission/scripts/; robot tests run over SSH — why: reviewable diffs — cost if wrong: none.
Ruling B: find_part_pids/force_stop take patterns from PART_PATTERNS which tests monkeypatch to a unique dummy token (e.g. "sdd_dummy_proc_xyz"); tests must never match real robot processes — why: user's robot is live — cost if wrong: killing the real stack mid-session.
Ruling C: execute T7 (humanizer) before T6 — why: T6 consumes it — cost: none.
Task 1: minor (deferred): zombies not reaped promptly after new stop path
Task 1: minor (deferred): _group_pids scans all procs every 0.1 s while stopping
Task 1: minor (deferred): tests' -SIGINT returncode assumptions / 2 s margin / needless importlib.reload
Task 1: minor (deferred): /restart returns ok immediately; failures only in log (UI must show log)
Task 1: cannot-verify: launch children in separate pgids -> /down reports stopped while nodes survive; check at T5 deploy (Ruling: T5 deploy must verify /down leaves no part processes; if not, /down sweeps pattern matches after group exits)
Task 1: cannot-verify: psutil present on robot — CONFIRMED (5.9.0)
User instruction (2026-12-11): finish all tasks, ensure nothing running on robot, suspend robot, then suspend PC. Task 11 (real-robot E2E, needs user present) deferred.
Task 1: minor (deferred): /down busy returns ok:true "already stopping X" (client may read as success)
Task 1: minor (deferred): basename rule can still match `ros2 topic echo /amcl_pose`-style tools by node/topic arg; same-session exclusion skips hand-launches from bridge's own terminal
Ruling D: Tasks 2-5 dispatched as ONE implementer + ONE review (same two files, small, same shape; user asked to stay within usage) — why: cost — cost if wrong: larger review diff.
Tasks 2-5: minor (deferred): M4 disk check uses / not bag dir; M6 same-second bag name collision; M8 /servos can hold servo_lock 9 s; M9 arm_available fragile to stray echo subscribers
Tasks 2-5: cannot-verify -> Task 11 (user present): base cmd_vel timeout; mission state stuck EXECUTING blocks teleop; 500 MB bag finalize time; wheels-lifted HTTP test of /teleop /arm /bag; teleop vs /skill goto concurrency
Task 7: minor -> folded into Task 6 dispatch (Ruling E: visible on main view): next_to/zone place wording, acronym lowercase in caption, empty sub-line when step out of range
Task 7: minor (deferred): FAILED step=0 marks step 1 failed; generic failure shows raw ROS text; line() has no ROS level so unmatched ERROR lines show as info; 'to go to' caption grammar
Tasks 2-5: minor (deferred): graceful_exit steps not individually guarded; _state non-dict JSON payload could raise out of spin_once; shutdown() double SIGINT during in-progress stop; start_panel_bridge.sh stop may not wait 5 s for bag close
Tasks 2-5: minor (deferred): /servos returns null rows while nav starting
Task 6: implemented 7fa82ea; review: spec OK except speech WS msg -> Ruling F: speech deferred to Task 10 (plan puts panel/speech.py there) — cost: none.
Task 6: minor (deferred): large bridge downloads buffered; api_connect host validation/non-dict body/load_cfg non-dict/save_cfg drops keys; retarget mid-poll false restart line; recorder edge cases (new command during EXPLORING merges, unknown states -> CANCELLED, outage in ended time, 500-line replay inflates retries, private _split_item import); humanize.py:125 line continuation; zone images no-store; weak assert in test_no_token_and_connect; no slow-client/disk-fail tests (being added)
Task 6: minor (deferred): _rec_failed never cleared; HEAD proxied; /local/summary unguarded; stray whitespace line test_server.py:465; sender exceptions unlogged
Task 8: minor (deferred): log dedupe across server restart needs server boot id; boxes tied to last.zone may mismatch newest frame; mission clock starts at page open; battery banner not cleared if battery_v disappears; history draft lost after Backspace
Task 8: minor (deferred): pose confirm opened idle doesn't re-check ACTIVE at send; Space talk blocked while a button keeps focus after mouse click
Task 9: implemented 57cd25e..154d742 (opus). User flagged usage -> Ruling G: remaining dispatches use sonnet
Ruling H: fix round 1 goes to a FRESH sonnet implementer (not resuming the opus one) — user flagged usage — cost if wrong: slightly more context re-reading
Task 9: minor (deferred): M8 bag names with dots can't be copied; RemoteRun/get_dir lack automated coverage beyond new tests; start script stdout detach unverified
Task 9: minor (deferred): raw 0x03 byte literal in ssh.py:166 (restore b'\x03'); get_pty/exec no own timeout; late 409 leaves force prompt armed; focus into speed slider stops driving; copy/run SSH endpoints lack generic Exception->502
Task 10: minor (deferred): mute stop() on event loop; speech probe ignores status code (one replay); PortAudioError not caught (traceback per sentence); local_session reads whole CSV; pyw log no rotation + silent import failure; export CSV formula injection / newline in summary / case collisions / TypeError 500
Task 11: deferred — needs user at the robot (ledger cannot-verify list feeds it)
Final review: Important 1 STOP vs in-flight teleop; 2 first-run token prompt; 3 /down unverified on robot; 4 battery thresholds; 5 fake bridge lacks real empty/error states. Fix wave dispatched (sonnet) for 1, 2 + minors (_state guard, servo poll pause during mission, PortAudioError, raw 0x03, log rotation).
Ruling I: battery thresholds stay at red < 10.5 V / amber < 11.3 V — the robot-side guide says 12.6 V full and the arm fails below ~10 V; the 9.1 V reading was a genuinely low battery — cost if wrong: a permanent red banner, easy to retune.
Ruling J: /down process-leak check (final Important 3) and the fake-bridge vs real-bridge manual pass (Important 5) move to Task 11 with the user present — checking needs stopping the user's running robot stack — cost if wrong: Stop part may report stopped while nodes survive until then.
Final fix wave: re-review clean (7 addressed). Minor (deferred): 409 just-stopped note wording misleading; second audio failure no toast; second pyw launch shares panel.log
```

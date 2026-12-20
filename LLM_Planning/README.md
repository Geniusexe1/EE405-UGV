# LLM_Planning

Earlier lab: a Gemini planner that turns a command into an action list, with parsing, validation and a retry loop.
Its ideas (validate every plan, retry with the reason) carried over into `demo_mission/demo_mission/llm_planner.py`.

| File | Purpose |
|---|---|
| `team5_submission.py` | Lab submission: planner with `parse_action_list` and `validate_plan` |
| `test_gemini.py` | Connection test |

The Gemini key is read from the environment variable `API_KEY`.

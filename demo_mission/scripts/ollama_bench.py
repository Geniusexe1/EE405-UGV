#!/usr/bin/env python3
"""Quick health check + benchmark for the local ollama planner.

Usage:
  python3 ollama_bench.py                       # default command, 3 runs
  python3 ollama_bench.py -c "put green next to the horse" -n 1
  python3 ollama_bench.py --model qwen2.5:3b --host http://localhost:11434

Checks the server is up, sends a planning prompt with format=json and
temperature 0, and prints latency, tokens/s and whether the output is a
valid plan. Stdlib only, no API keys.
"""
import argparse
import json
import sys
import time
import urllib.request

SKILLS = {"goto", "scan_zone", "pick", "place_on", "press_button", "say", "done"}

SYSTEM = """You are the task planner of a mobile robot with an arm.
Skills (exactly one arg string each, "" if none):
- goto(zone): zone_1 | zone_2 | zone_3 | home
- scan_zone(): ""
- pick(color): red | green | blue
- place_on(target): cube_<color> | hole | next_to:<picture> | zone_N
- press_button(): ""
- say(text): short sentence to speak
- done(): ""
Rules: you must goto the zone that holds an object before you pick it or place on it.
You can hold only one cube. End the plan with done.
Answer ONLY with JSON: {"plan":[{"skill":"...","arg":"..."}],"say":"one short sentence"}"""

WORLD = {
    "items": [
        {"label": "cube_red", "zone": "zone_1", "x": 1.2, "y": 0.4, "z": 0.015},
        {"label": "cube_blue", "zone": "zone_2", "x": 2.0, "y": -0.3, "z": 0.015},
        {"label": "cube_green", "zone": "zone_3", "x": 0.5, "y": 1.1, "z": 0.015},
        {"label": "hole", "zone": "zone_2", "x": 2.2, "y": -0.5, "z": 0.0},
        {"label": "button", "zone": "zone_3", "x": 0.6, "y": 1.4, "z": 0.0},
    ],
    "zones": {"zone_1": {"picture": "horse"}, "zone_2": {"picture": "cat"},
              "zone_3": {"picture": "tree"}},
}


def http(host, path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(host + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def check_plan(text):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return False, f"invalid JSON: {e}"
    plan = obj.get("plan")
    if not isinstance(plan, list) or not plan:
        return False, "missing/empty 'plan' list"
    bad = [s for s in plan if not isinstance(s, dict) or s.get("skill") not in SKILLS]
    if bad:
        return False, f"unknown skills: {bad}"
    return True, f"{len(plan)} steps"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("-c", "--command", default="stack blue on red, then press the button")
    ap.add_argument("-n", "--runs", type=int, default=3)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--keep-alive", default="2m")
    ap.add_argument("--num-gpu", type=int, default=None,
                    help="layers on GPU (99 = all); default lets ollama decide")
    ap.add_argument("--timeout", type=float, default=120.0, help="per request, seconds")
    args = ap.parse_args()

    try:
        ver = http(args.host, "/api/version", timeout=3)["version"]
    except Exception as e:
        print(f"ollama NOT reachable at {args.host}: {e}\n"
              "start it: ~/ros2_ws/src/demo_mission/scripts/start_ollama.sh "
              "(or sudo systemctl start ollama)")
        return 1
    tags = [m["name"] for m in http(args.host, "/api/tags")["models"]]
    print(f"ollama {ver} up; models: {tags}")
    if args.model not in tags:
        print(f"model {args.model} missing: run `ollama pull {args.model}`")
        return 1

    user = json.dumps({"command": args.command, "world": WORLD})
    body = {
        "model": args.model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user}],
        "format": "json",
        "stream": False,
        "keep_alive": args.keep_alive,
        "options": {"temperature": 0, "num_ctx": args.num_ctx, "num_predict": 400},
    }
    if args.num_gpu is not None:
        body["options"]["num_gpu"] = args.num_gpu
    ok_all = True
    for i in range(args.runs):
        t0 = time.time()
        try:
            r = http(args.host, "/api/chat", body, timeout=args.timeout)
        except Exception as e:  # timeout / 500 (e.g. RAM or CPU starved)
            print(f"\n--- run {i + 1}: FAILED after {time.time() - t0:.1f}s: {e!r}")
            ok_all = False
            continue
        wall = time.time() - t0
        ns = 1e9
        load = r.get("load_duration", 0) / ns
        pin, pdur = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 1) / ns
        gout, gdur = r.get("eval_count", 0), r.get("eval_duration", 1) / ns
        text = r["message"]["content"]
        ok, why = check_plan(text)
        ok_all &= ok
        print(f"\n--- run {i + 1}: wall {wall:.2f}s | load {load:.2f}s | "
              f"prompt {pin} tok @ {pin / max(pdur, 1e-9):.0f} tok/s | "
              f"gen {gout} tok @ {gout / max(gdur, 1e-9):.1f} tok/s | {'OK' if ok else 'BAD'}: {why}")
        if i == 0 or not ok:
            print(text)
    try:
        ps = http(args.host, "/api/ps")["models"]
        for m in ps:
            print(f"\nloaded: {m['name']} size {m['size'] / 2**30:.2f} GiB, "
                  f"on GPU {m.get('size_vram', 0) / 2**30:.2f} GiB, ctx {m.get('context_length', '?')}")
    except Exception:
        pass
    return 0 if ok_all else 2


if __name__ == "__main__":
    sys.exit(main())

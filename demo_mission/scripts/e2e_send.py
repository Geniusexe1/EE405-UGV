#!/usr/bin/env python3
"""Send commands to mission_manager and wait for each mission to finish (for mock end-to-end tests).

  export ROS_DOMAIN_ID=42
  python3 e2e_send.py "stack blue on red" "put the red cube in the hole and press the button"
  python3 e2e_send.py --cancel-after 5 "stack blue on red"       # tests /mission/cancel
  python3 e2e_send.py --start "stack blue on red"                # /mission/start (use_asr; mock asr_text = command)
Prints the final /mission/state JSON per command, plus total time.
"""
import argparse
import json
import os
import sys
import time

if os.environ.get('ROS_DOMAIN_ID', '0') == '11':
    sys.exit('e2e_send: refusing to run on ROS_DOMAIN_ID=11 (real robot). export ROS_DOMAIN_ID=42')

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from demo_mission.common import LATCHED  # noqa: E402

FINAL = {'DONE', 'FAILED', 'CANCELLED'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('commands', nargs='+')
    ap.add_argument('--timeout', type=float, default=600)
    ap.add_argument('--cancel-after', type=float, default=0)
    ap.add_argument('--double', action='store_true', help='send each command twice (busy test)')
    ap.add_argument('--start', action='store_true',
                    help='trigger with /mission/start instead of publishing (command = what the mock asr hears)')
    a = ap.parse_args()
    rclpy.init()
    n = Node('e2e_send')
    st = {}
    n.create_subscription(String, '/mission/state', lambda m: st.update(json.loads(m.data)), LATCHED)
    pub = n.create_publisher(String, '/mission/command', 10)
    cancel = n.create_client(Trigger, '/mission/cancel')
    start = n.create_client(Trigger, '/mission/start')
    t_end = time.time() + 5
    while (pub.get_subscription_count() == 0 or not st) and time.time() < t_end:
        rclpy.spin_once(n, timeout_sec=0.1)
    results = []
    for cmd in a.commands:
        st.clear()
        t0 = time.time()
        if a.start:
            start.wait_for_service(timeout_sec=5)
            r = start.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(n, r, timeout_sec=60)
            print(f'/mission/start -> {r.result()}')
        else:
            pub.publish(String(data=cmd))
        if a.double:
            time.sleep(0.5)
            pub.publish(String(data=cmd + ' (duplicate)'))
        seen, cancelled = [], False
        while time.time() - t0 < a.timeout:
            rclpy.spin_once(n, timeout_sec=0.1)
            s = st.get('state')
            if s and (not seen or seen[-1] != s):
                seen.append(s)
            if a.cancel_after and not cancelled and time.time() - t0 > a.cancel_after:
                cancelled = True
                r = cancel.call_async(Trigger.Request())
                rclpy.spin_until_future_complete(n, r, timeout_sec=3)
                print(f'cancel -> {r.result()}')
            if s in FINAL and st.get('command') == cmd:
                break
        dt = time.time() - t0
        plan = ' -> '.join(f"{p['skill']}({p['arg']})" for p in st.get('plan', []))
        print(f'\n== {cmd!r}: {st.get("state")} in {dt:.1f}s  states={seen}\n   plan: {plan or "-"}\n'
              f'   detail: {st.get("detail")}')
        results.append(st.get('state'))
        time.sleep(1)
    rclpy.shutdown()
    print('\nRESULTS:', results)


if __name__ == '__main__':
    main()

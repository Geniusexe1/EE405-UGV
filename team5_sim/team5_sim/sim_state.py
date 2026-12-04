#!/usr/bin/env python3
"""Print /sim/state once (or --watch): ground truth of the simulated arena.

    ros2 run team5_sim sim_state [--json] [--watch]"""
import json
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def summary(s):
    lines = [f"seed {s['seed']}  table_height {s['table_height']}  t {s.get('t')} s"]
    r = s['robot']
    loc = s.get('localization') or {}
    lines.append(f"robot true ({r['x']:.3f}, {r['y']:.3f}, {r['yaw']:.3f})  loc err "
                 f"{loc.get('err_xy_cm', '?')} cm / {loc.get('err_yaw_deg', '?')} deg")
    for c, v in s['cubes'].items():
        lines.append(f"cube {c:5s} ({v['x']:.3f}, {v['y']:.3f}, {v['z']:.3f}) on {v['on']:10s} zone {v['zone']}"
                     f"{'  IN HOLE' if v['in_hole'] else ''}{'  HELD' if v['attached'] else ''}")
    lines.append(f"stacks (bottom->top): {s['stacks']}")
    b = s['button']
    lines.append(f"button {b['zone']} ({b['x']:.3f}, {b['y']:.3f}) pressed={b['pressed']}   hole {s['hole']['zone']} "
                 f"({s['hole']['x']:.3f}, {s['hole']['y']:.3f})")
    lines.append('pictures: ' + ', '.join(f"{z}={p['name']}@({p['x']:.2f},{p['y']:.2f})" for z, p in s['pictures'].items()))
    lines.append(f"gripper {s['gripper']}  collisions {s['n_collisions']}")
    for c in s['collisions']:
        lines.append(f"  COLLISION t={c['t']}: {c['event']}")
    for e in s['events'][-10:]:
        lines.append(f"  event t={e['t']}: {e['event']}")
    return '\n'.join(lines)


def main():
    rclpy.init()
    n = Node('sim_state_cli')
    raw = '--json' in sys.argv
    watch = '--watch' in sys.argv
    got = []

    def cb(m):
        got.append(m.data)
        s = json.loads(m.data)
        print(json.dumps(s, indent=1) if raw else summary(s), flush=True)
        if watch:
            print('-' * 60)

    n.create_subscription(String, '/sim/state', cb, LATCHED)
    try:
        while rclpy.ok() and (watch or not got):
            rclpy.spin_once(n, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()

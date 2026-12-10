#!/usr/bin/env python3
"""Run one scan_zone and save a still camera frame + the arm joint angles at every look pose.
Used to check the camera position in the arm model against things of known size (30 mm cube, hole opening).

    python3 record_looks.py [out_dir, default ~/datasets/cam_fit/<time>]

Needs navigation (camera), the cube detector and mission.launch.py running. Moves ONLY the arm (the scan)."""
import json
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from interfaces.srv import SetString
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(time.strftime('~/datasets/cam_fit/%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)
    rclpy.init()
    n = Node('record_looks')
    g = {}
    n.create_subscription(Image, '/depth_cam/rgb/image_raw', lambda m: g.__setitem__('rgb', m), qos_profile_sensor_data)
    n.create_subscription(JointState, '/controller_manager/joint_states', lambda m: g.__setitem__('js', m), 1)
    cli = n.create_client(SetString, '/skill/scan_zone')
    if not cli.wait_for_service(5.0):
        print('no /skill/scan_zone (is mission.launch.py running?)')
        return
    fut = cli.call_async(SetString.Request(data=''))
    meta, last_q, last_img, t_still, saved_q, t0 = [], None, None, time.time(), None, time.time()
    while not fut.done() and time.time() - t0 < 150:
        rclpy.spin_once(n, timeout_sec=0.1)
        if 'js' not in g or 'rgb' not in g:
            continue
        js = dict(zip(g['js'].name, g['js'].position))
        q = [js[f'joint{i}'] for i in range(1, 6)]
        m = g['rgb']
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1]
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.int16)
        moving = last_q is None or max(abs(a - b) for a, b in zip(q, last_q)) > 1e-4 \
            or last_img is None or np.abs(small - last_img).mean() > 1.5       # commanded pose OR the picture changes
        last_q, last_img = q, small
        if moving:
            t_still = time.time()
            continue
        # the joint topic shows the COMMANDED pose at once; the arm arrives ~1.2 s later: wait for a still picture
        if time.time() - t_still > 1.0 and saved_q != q:
            k = len(meta)
            cv2.imwrite(os.path.join(out, f'{k}.png'), img)
            meta.append({'k': k, 'q': q})
            saved_q = q
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'))
    print(f'{len(meta)} frames in {out}')
    print(fut.result().message[:600] if fut.done() else 'scan did not finish')


if __name__ == '__main__':
    main()

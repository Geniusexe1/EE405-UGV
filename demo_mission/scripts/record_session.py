#!/usr/bin/env python3
"""Light "rosbag" for troubleshooting grabs (the disk is too full for a real bag of the camera):
camera frames as JPEG at ~5 Hz, arm joint angles (commanded), real servo positions when they answer, cube
detections, gripper reads and the skill_server log lines, all with time stamps.

    python3 record_session.py [minutes, default 10]      ->  ~/datasets/sessions/<time>/  (frames/*.jpg, log.jsonl)
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    out = os.path.expanduser(time.strftime('~/datasets/sessions/%m%d_%H%M%S'))
    os.makedirs(out + '/frames', exist_ok=True)
    rclpy.init()
    n = Node('record_session')
    f = open(out + '/log.jsonl', 'w')
    st = {'t_img': 0.0, 'k': 0, 'q': None}

    def w(kind, **kw):
        f.write(json.dumps({'t': round(time.time(), 3), 'kind': kind, **kw}) + '\n')
        f.flush()

    def img(m):
        if time.time() - st['t_img'] < 0.2:
            return
        st['t_img'] = time.time()
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1]
        cv2.imwrite(f'{out}/frames/{st["k"]:05d}.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, 85])
        w('frame', k=st['k'], q=st['q'])
        st['k'] += 1

    def js(m):
        d = dict(zip(m.name, m.position))
        q = [round(float(d.get(f'joint{i}', 0.0)), 4) for i in range(1, 6)] + [round(float(d.get('r_joint', 0.0)), 4)]
        if q != st['q']:
            st['q'] = q
            w('joints', q=q)

    n.create_subscription(Image, '/depth_cam/rgb/image_raw', img, qos_profile_sensor_data)
    n.create_subscription(JointState, '/controller_manager/joint_states', js, 10)
    n.create_subscription(String, '/yolo_detector/cubes', lambda m: w('cubes', data=m.data[:1500]), 5)
    n.create_subscription(Log, '/rosout', lambda m: w('log', node=m.name, msg=m.msg[:1500])
                          if m.name in ('skill_server', 'mission_manager', 'llm_planner') else None, 50)
    print('recording to', out, flush=True)
    t0 = time.time()
    while rclpy.ok() and time.time() - t0 < minutes * 60:
        rclpy.spin_once(n, timeout_sec=0.1)
    print(st['k'], 'frames')


if __name__ == '__main__':
    main()

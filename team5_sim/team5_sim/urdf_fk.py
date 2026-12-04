"""Forward kinematics straight from the robot's URDF (the same xacro robot_state_publisher uses), so the
simulated camera / fingertips sit exactly where TF says they are for the same joint angles."""
import os
import subprocess
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def default_xacro():
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory('jetrover_description'), 'urdf', 'jetrover.xacro')
        if os.path.exists(p):
            return p
    except Exception:
        pass
    return os.path.expanduser('~/ros2_ws/src/simulations/jetrover_description/urdf/jetrover.xacro')


class UrdfChain:
    def __init__(self, urdf_xml=None, xacro_path=None):
        if urdf_xml is None:
            urdf_xml = subprocess.run(['xacro', xacro_path or default_xacro()], check=True,
                                      capture_output=True, text=True).stdout
        root = ET.fromstring(urdf_xml)
        self.joints = {}   # child link -> (name, parent, T_origin, type, axis)
        for j in root.findall('joint'):
            o = j.find('origin')
            xyz = [float(v) for v in (o.get('xyz', '0 0 0').split() if o is not None else [0, 0, 0])]
            rpy = [float(v) for v in (o.get('rpy', '0 0 0').split() if o is not None else [0, 0, 0])]
            T = np.eye(4)
            T[:3, :3] = _rpy(*rpy)
            T[:3, 3] = xyz
            a = j.find('axis')
            axis = [float(v) for v in a.get('xyz').split()] if a is not None else [0, 0, 1]
            self.joints[j.find('child').get('link')] = (j.get('name'), j.find('parent').get('link'), T,
                                                        j.get('type'), axis)

    def chain(self, link, base='base_footprint'):
        out = []
        while link != base:
            if link not in self.joints:
                raise KeyError(f'{link} not connected to {base}')
            out.append(self.joints[link])
            link = self.joints[link][1]
        return out[::-1]

    def fk(self, link, q, base='base_footprint'):
        """4x4 pose of ``link`` in ``base`` for joint values q (dict name -> rad; missing = 0)."""
        T = np.eye(4)
        for name, _, To, typ, axis in self.chain(link, base):
            T = T @ To
            if typ in ('revolute', 'continuous'):
                R = np.eye(4)
                R[:3, :3] = _axis_angle(axis, q.get(name, 0.0))
                T = T @ R
        return T


# optical frame of the colour camera in depth_cam_link (orbbec convention, rpy -pi/2, 0, -pi/2)
T_CAMLINK_OPTICAL = np.eye(4)
T_CAMLINK_OPTICAL[:3, :3] = _rpy(-np.pi / 2, 0.0, -np.pi / 2)

from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'yolo_detector'
setup(
    name=package_name, version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='student', maintainer_email='student@example.com',
    description='EE405 YOLO detection and cube pose estimation', license='MIT',
    entry_points={'console_scripts': [
        'detection_node = yolo_detector.yolo_detection_node:main',
        'pose_node = yolo_detector.yolo_pose_node:main',
    ]},
)

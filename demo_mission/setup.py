import os
from glob import glob
from setuptools import setup

package_name = 'demo_mission'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team5',
    maintainer_email='team5@example.com',
    description='EE405 Team 5 final demo mission package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'zone_recorder = demo_mission.zone_recorder:main',
            'skill_server = demo_mission.skill_server:main',
            'mission_manager = demo_mission.mission_manager:main',
            'world_model_node = demo_mission.world_model_node:main',
            'vlm_detector = demo_mission.vlm_detector:main',
            'llm_planner = demo_mission.llm_planner:main',
            'tts_node = demo_mission.tts_node:main',
            'wheel_limiter = demo_mission.wheel_limiter:main',
            'asr_node = demo_mission.asr_node:main',
            'depth_obstacles = demo_mission.depth_obstacles:main',
        ],
    },
)

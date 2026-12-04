import os
from glob import glob

from setuptools import setup

package_name = 'team5_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'config', 'maps'), glob('config/maps/*')),
        (os.path.join('share', package_name, 'config', 'zone_scans_sim'), glob('config/zone_scans_sim/*')),
        (os.path.join('share', package_name, 'assets', 'pictures'), glob('assets/pictures/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Team 5',
    maintainer_email='team5@example.com',
    description='JetRover demo arena simulator',
    license='MIT',
    entry_points={
        'console_scripts': [
            'sim_robot = team5_sim.sim_robot:main',
            'sim_skill_server = team5_sim.sim_skill_server:main',
            'make_zone_scans = team5_sim.make_zone_scans:main',
            'sim_state = team5_sim.sim_state:main',
        ],
    },
)

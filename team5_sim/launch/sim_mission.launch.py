"""demo_mission nodes for the SIM (same as demo_mission/launch/mission.launch.py, but skill_server is
team5_sim's wrapper that docks against the SIM reference scans in team5_sim/config/zone_scans_sim).

    export ROS_DOMAIN_ID=50
    ros2 launch team5_sim sim_mission.launch.py [nodes:=skill_server,world_model_node,...]
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ALL = ['skill_server', 'world_model_node', 'vlm_detector', 'llm_planner', 'tts_node', 'mission_manager']


def setup(context):
    if os.environ.get('ROS_DOMAIN_ID', '') in ('11', ''):
        raise RuntimeError('team5_sim: export ROS_DOMAIN_ID=50 first (never 11 = the real robot)')
    names = [n.strip() for n in LaunchConfiguration('nodes').perform(context).split(',') if n.strip()]
    out = []
    for n in names:
        if n == 'skill_server':
            out.append(Node(package='team5_sim', executable='sim_skill_server', name='skill_server', output='screen',
                            parameters=[{'scans_dir': LaunchConfiguration('scans_dir').perform(context),
                                         'reach_dr': 0.0, 'hole_precise': False, 'hole_dock': False, 'arm_calib_file': '',
                                         'cam_fix': [0.0, 0.0, 0.0, 0.0], 'j3_offset_deg': 0.0}]))   # sim arm is exact
        elif n == 'tts_node':   # sim: no sound, no HTTP port (the real tts_node may hold 8766)
            out.append(Node(package='demo_mission', executable=n, name=n, output='screen',
                            parameters=[{'player': LaunchConfiguration('tts_player').perform(context),
                                         'http_port': 0}]))
        elif n == 'mission_manager':   # quick exploration (view pose + one Gemini picture) is not modelled in the sim yet
            out.append(Node(package='demo_mission', executable=n, name=n, output='screen',
                            parameters=[{'quick_explore': False}]))
        else:
            out.append(Node(package='demo_mission', executable=n, name=n, output='screen'))
    return out


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('nodes', default_value=','.join(ALL)),
        DeclareLaunchArgument('tts_player', default_value='none', description='none | auto | aplay | paplay'),
        DeclareLaunchArgument('scans_dir', default_value=os.path.expanduser(
            '~/ros2_ws/src/team5_sim/config/zone_scans_sim')),
        OpaqueFunction(function=setup),
    ])

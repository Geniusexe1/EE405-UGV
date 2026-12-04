"""Starts the demo_mission nodes. Nav2 (navigation.launch.py map:=arena), the robot controller
and the depth camera are started separately; see CLAUDE.md "How to run"."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    names = ['skill_server', 'world_model_node', 'vlm_detector', 'llm_planner', 'tts_node', 'mission_manager']
    return LaunchDescription([
        Node(package='demo_mission', executable=n, name=n, output='screen') for n in names
    ])

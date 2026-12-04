"""team5_sim: simulated JetRover + REAL Nav2 stack (saved arena map, our nav2 params, wheel_limiter,
depth_obstacles) -- replaces `navigation.launch.py map:=arena` (which would start the real hardware).

    export ROS_DOMAIN_ID=50   # NEVER 11 (the real robot); this launch refuses 11
    ros2 launch team5_sim sim.launch.py seed:=3 table_height:=0.0 gt_cubes:=true camera_rate:=4.0

Then: ros2 launch team5_sim sim_mission.launch.py  (demo_mission nodes, skill_server with SIM ref scans)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def pkg(name, src):
    if os.environ.get('need_compile', 'False') == 'True':
        return get_package_share_directory(name)
    return src


def setup(context):
    dom = os.environ.get('ROS_DOMAIN_ID', '0')
    if dom in ('11', ''):
        raise RuntimeError(f'team5_sim: ROS_DOMAIN_ID={dom!r}. Use a sim domain (export ROS_DOMAIN_ID=50) '
                           'so nothing can reach the real robot (domain 11).')
    os.environ.setdefault('need_compile', 'False')
    os.environ.setdefault('HOST', '/')
    os.environ.setdefault('MASTER', '/')
    nav_dir = pkg('navigation', '/home/ubuntu/ros2_ws/src/navigation')
    slam_dir = pkg('slam', '/home/ubuntu/ros2_ws/src/slam')
    desc_dir = pkg('jetrover_description', '/home/ubuntu/ros2_ws/src/simulations/jetrover_description')
    periph_dir = pkg('peripherals', '/home/ubuntu/ros2_ws/src/peripherals')
    lc = lambda n: LaunchConfiguration(n).perform(context)

    sim = Node(package='team5_sim', executable='sim_robot', name='sim_robot', output='screen',
               parameters=[{'seed': int(lc('seed')), 'table_height': float(lc('table_height')),
                            'gt_cubes': lc('gt_cubes') == 'true', 'camera_rate': float(lc('camera_rate'))}])
    # joint_state_publisher (source /controller_manager/joint_states) + robot_state_publisher, as on the robot
    description = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(desc_dir, 'launch/robot_description.launch.py')),
        launch_arguments={'use_gui': 'false', 'use_rviz': 'false', 'use_sim_time': 'false',
                          'frame_prefix': '', 'namespace': '', 'use_namespace': 'false'}.items())
    # the vendor lidar filter chain: /scan_raw -> /scan
    lidar_filter = Node(package='laser_filters', executable='scan_to_scan_filter_chain', output='screen',
                        parameters=[os.path.join(periph_dir, 'config/lidar_filters_config_a1.yaml')],
                        remappings=[('scan', '/scan_raw'), ('scan_filtered', '/scan')])
    actions = [sim, description, lidar_filter]
    if lc('nav') == 'true':
        nav = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav_dir, 'launch/include/bringup.launch.py')),
            launch_arguments={'use_sim_time': 'false',
                              'map': lc('map_yaml') or os.path.join(slam_dir, 'maps', lc('map') + '.yaml'),
                              'params_file': os.path.join(nav_dir, 'config', 'nav2_params.yaml'),
                              'namespace': '', 'use_namespace': 'false', 'autostart': 'true',
                              'use_teb': 'true'}.items())
        actions.append(TimerAction(period=float(lc('nav_delay')), actions=[nav]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='0'),
        DeclareLaunchArgument('table_height', default_value='-1.0', description='< 0: from config/sim_world.yaml'),
        DeclareLaunchArgument('gt_cubes', default_value='true', description='ground-truth /yolo_detector/cubes'),
        DeclareLaunchArgument('camera_rate', default_value='4.0'),
        DeclareLaunchArgument('nav', default_value='true'),
        DeclareLaunchArgument('nav_delay', default_value='4.0'),
        DeclareLaunchArgument('map', default_value='arena'),
        DeclareLaunchArgument('map_yaml', default_value='', description='full path, overrides map (e.g. the '
                              'team5_sim config/maps/arena_clean.yaml experiment)'),
        OpaqueFunction(function=setup),
    ])

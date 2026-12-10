from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model_path', default_value='~/ros2_ws/src/yolo_detector/checkpoints/best_arena_v1.pt'),  # 2026-12-10: fine-tuned on arena views; team original = best.pt
        DeclareLaunchArgument('image_topic', default_value='/depth_cam/rgb/image_raw'),
        DeclareLaunchArgument('calib_file_path', default_value='~/ros2_ws/src/yolo_detector/checkpoints/camera_calibration.npz'),
        Node(package='yolo_detector', executable='pose_node', output='screen',
             parameters=[{'model_path': LaunchConfiguration('model_path'), 'image_topic': LaunchConfiguration('image_topic'), 'calib_file_path': LaunchConfiguration('calib_file_path')}]),
    ])

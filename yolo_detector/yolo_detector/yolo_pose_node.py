import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

# Import the estimator class from the utils module
from yolo_detector.utils.yolo_pose import YoloPoseEstimator

import json

from geometry_msgs.msg import Pose
from std_msgs.msg import String
from scipy.spatial.transform import Rotation

class YoloPoseNode(Node):
    def __init__(self):
        super().__init__('yolo_pose_node')
        
        # Initialize CvBridge and YOLO Estimator
        self.bridge = CvBridge()
        # Paths/topic come from launch parameters (see launch/pose_estimation.launch.py); '~' is expanded
        self.declare_parameter('model_path', '~/ros2_ws/src/yolo_detector/checkpoints/best_arena_v1.pt')
        self.declare_parameter('calib_file_path', '~/ros2_ws/src/manipulation_experiment/resources/camera_calibration.npz')
        self.declare_parameter('image_topic', '/depth_cam/rgb/image_raw')
        model_path = os.path.expanduser(self.get_parameter('model_path').value)
        calib_file_path = os.path.expanduser(self.get_parameter('calib_file_path').value)
        image_topic = self.get_parameter('image_topic').value
        self.get_logger().info(f"model: {model_path} | calib: {calib_file_path} | image: {image_topic}")
        self.estimator = YoloPoseEstimator(model_path=model_path, calib_file_path=calib_file_path)

        # Subscriber for the camera image topic
        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            10)
            
        # Publisher for the processed image (optional, for visualization in RViz)
        self.publisher = self.create_publisher(Image, '/yolo_detector/pose_image', 10)
        self.pose_publisher = self.create_publisher(Pose, '/yolo_detector/cube_pose', 10)
        # ALL cubes with colour, JSON list in std_msgs/String (camera optical frame, see process_all_cubes)
        self.cubes_publisher = self.create_publisher(String, '/yolo_detector/cubes', 10)
        self.get_logger().info("YOLO Pose Estimation Node has been started.")

    def image_callback(self, msg):
        try:
            # Convert ROS Image message to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # Process the frame using the existing method
            drawn_image, detected_objects, cubes = self.estimator.process_all_cubes(cv_image)
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            for c in cubes:
                c['frame'] = msg.header.frame_id
                c['stamp'] = stamp
            # published every frame (also "[]") so consumers can tell "nothing seen" from "no data"
            self.cubes_publisher.publish(String(data=json.dumps(cubes)))
            
            # Publish the result for monitoring
            result_msg = self.bridge.cv2_to_imgmsg(drawn_image, "bgr8")
            self.publisher.publish(result_msg)
            
            # Publish the cube pose (camera frame, meters) on /yolo_detector/cube_pose
            if detected_objects:
                # Fetch the first detected object from the dictionary's values
                target = list(detected_objects.values())[0]
                
                # Access attributes using dot notation, not dictionary keys
                tvec = target.tvec.flatten()
                rvec = target.rvec.flatten()

                pose_msg = Pose()
                
                # XYZ setting (Translation)
                pose_msg.position.x = float(tvec[0])
                pose_msg.position.y = float(tvec[1])
                pose_msg.position.z = float(tvec[2])
                
                # rvec to Quaternion
                quat = Rotation.from_rotvec(rvec).as_quat() # [x, y, z, w]
                pose_msg.orientation.x = float(quat[0])
                pose_msg.orientation.y = float(quat[1])
                pose_msg.orientation.z = float(quat[2])
                pose_msg.orientation.w = float(quat[3])

                self.pose_publisher.publish(pose_msg)
            
        except Exception as e:
            self.get_logger().error(f"Failed to process image: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = YoloPoseNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

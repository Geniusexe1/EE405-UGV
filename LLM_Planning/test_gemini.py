from google import genai
from google.genai import types
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

API_KEY = os.environ['API_KEY']

def get_image_bytes():
    rclpy.init()
    node = Node('image_capture')
    image_bytes = None

    def callback(msg):
        nonlocal image_bytes
        image_bytes = bytes(msg.data)

    sub = node.create_subscription(CompressedImage, '/depth_cam/rgb/image_raw/compressed', callback, 1)
    while image_bytes is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    return image_bytes

image_bytes = get_image_bytes()

client = genai.Client(api_key=API_KEY)

image = types.Part.from_bytes(data=image_bytes, mime_type='image/jpeg')

prompt= "What do you see in the image?"

response = client.models.generate_content(
    model='gemini-3.5-flash-lite',
    contents=[image,prompt]
)

print(response.text)

#!/usr/bin/env python3
"""TTS node (STUB - owner: Member C). Target backend: piper en_US-lessac-medium (local).

Interfaces (frozen, see NODE_MAP.md):
  sub  /tts/say   std_msgs/String  text to speak
  pub  /tts/done  std_msgs/Bool    True when playback finished
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String


class TtsNode(Node):
    def __init__(self):
        super().__init__('tts_node')
        self.done_pub = self.create_publisher(Bool, '/tts/done', 10)
        self.create_subscription(String, '/tts/say', self.say_cb, 10)
        self.get_logger().info('tts_node STUB ready (prints instead of speaking)')

    def say_cb(self, msg):
        self.get_logger().info(f'SAY: {msg.data}')  # TODO: piper -> aplay
        self.done_pub.publish(Bool(data=True))


def main():
    rclpy.init()
    rclpy.spin(TtsNode())


if __name__ == '__main__':
    main()

"""Decode fresh DICT_4X4_50 observations independently of navigation."""

import json

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String

CAMERAS = ('camera', 'camera_left', 'camera_right', 'camera_chin', 'camera_rearDown')


class ArucoNode(Node):
    def __init__(self):
        super().__init__('t5_aruco')
        self.max_age = self.declare_parameter('max_frame_age', 0.25).value
        cv2.setNumThreads(1)
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.parameters = cv2.aruco.DetectorParameters_create()
        self.output = self.create_publisher(String, '/aruco/detections', 5)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        for camera in CAMERAS:
            self.create_subscription(Image, f'/{camera}/image_raw', self.detect, qos)

    def age(self, msg):
        return (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9

    def detect(self, msg):
        if not -0.05 <= self.age(msg) <= self.max_age or msg.encoding != 'rgb8':
            return
        height, width, stride = msg.height, msg.width, msg.step
        if not height or not width or stride < width * 3 or len(msg.data) != height * stride:
            return
        pixels = np.ndarray((height, width, 3), np.uint8, buffer=msg.data, strides=(stride, 3, 1))
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        _, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)
        if ids is not None and -0.05 <= self.age(msg) <= self.max_age:
            data = json.dumps({'ids': sorted(set(ids.ravel().tolist()))}, separators=(',', ':'))
            self.output.publish(String(data=data))


def main():
    rclpy.init()
    node = ArucoNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

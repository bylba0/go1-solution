"""Local motion diagnostic only. Run on Course 2 m without Participant.

Place the robot at (1.5, 0, 0) with at least 2 m of free path ahead.
Run the independent Gazebo contact monitor before starting this command.
"""

import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import Bool


class Probe(Node):
    def __init__(self, height_offset):
        super().__init__('t5_local_gait_assessment')
        self.ready = False
        self.pose = None
        self.command = self.create_publisher(Twist, '/cmd_vel', 10)
        self.body_pose = self.create_publisher(Pose, '/body_pose', 10)
        self.height_offset = height_offset
        self.create_subscription(Bool, '/go1_ready', self.on_ready,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry, '/odom/ground_truth', self.on_pose, qos_profile_sensor_data)

    def on_ready(self, msg):
        self.ready = msg.data

    def on_pose(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        self.pose = (stamp, p.x, p.y, p.z, yaw)

    def phase(self, linear, angular, duration):
        msg = Twist()
        msg.linear.x, msg.angular.z = linear, angular
        first = self.pose
        last_send = 0.0
        deadline = time.monotonic() + 45
        while self.pose[0] - first[0] < duration:
            now = time.monotonic()
            if now > deadline:
                raise RuntimeError('Simulator did not advance')
            if now - last_send >= 0.025:
                self.command.publish(msg)
                if self.height_offset is not None:
                    offset = Pose()
                    offset.position.z = self.height_offset
                    offset.orientation.w = 1.0
                    self.body_pose.publish(offset)
                last_send = now
            rclpy.spin_once(self, timeout_sec=0.012)
        print(json.dumps({'v': linear, 'w': angular, 'offset_z': self.height_offset,
                          'start': first, 'finish': self.pose}), flush=True)

    def run(self):
        deadline = time.monotonic() + 45
        while not (self.ready and self.pose):
            if time.monotonic() > deadline:
                raise RuntimeError('No /go1_ready or public ground truth. Check local DDS settings.')
            rclpy.spin_once(self, timeout_sec=0.15)
        self.phase(0.0, 0.0, 2.0)
        for linear, angular in ((0.20, 0.0), (0.0, 0.12), (0.0, -0.12), (0.20, 0.06),
                                (0.16, -0.06), (0.14, 0.10), (0.0, 0.22), (0.0, -0.30)):
            self.phase(linear, angular, 2.6)
            self.phase(0.0, 0.0, 0.65)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--height-offset', type=float, choices=[0.0, 0.015, 0.025, 0.035, 0.045])
    args = parser.parse_args()
    rclpy.init(args=[])
    node = Probe(args.height_offset)
    try:
        node.run()
    finally:
        if rclpy.ok():
            node.command.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

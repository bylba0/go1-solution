"""Fail-closed final Twist output for the Gazebo/CHAMP participant."""

import math
import signal

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, Twist
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener


def planar_points(transform, x, y):
    p, q = transform.transform.translation, transform.transform.rotation
    return (p.x + (1 - 2 * (q.y*q.y + q.z*q.z)) * x + 2 * (q.x*q.y - q.w*q.z) * y,
            p.y + 2 * (q.x*q.y + q.w*q.z) * x + (1 - 2 * (q.x*q.x + q.z*q.z)) * y)


def stopping_clear(x, y, vx, wz, front, rear, side):
    # Conservative constant-speed envelope through command latency and braking.
    horizon = 0.16 + max(abs(vx) / 0.35, abs(wz) / 0.8)
    for t in np.linspace(0, horizon, max(2, math.ceil(horizon / 0.04) + 1)):
        angle = wz * t
        c, s = math.cos(angle), math.sin(angle)
        if abs(wz) > 1e-5:
            px, py = vx * s / wz, vx * (1 - c) / wz
        else:
            px, py = vx * t, 0.0
        dx, dy = x - px, y - py
        longitudinal, lateral = c * dx + s * dy, -s * dx + c * dy
        if np.any((longitudinal > -rear) & (longitudinal < front) & (np.abs(lateral) < side)):
            return False
    return True


class CommandGuard(Node):
    def __init__(self):
        super().__init__('t5_cmd_guard')
        self.front = self.declare_parameter('extent_front', 0.29).value
        # Include the rear thigh's swept envelope during a CHAMP pivot, not
        # just the trunk. A 0.27 m rear extent underestimates the raised gait.
        self.rear = self.declare_parameter('extent_rear', 0.34).value
        self.side = self.declare_parameter('extent_side', 0.21).value
        self.max_x = self.declare_parameter('max_forward_speed', 0.23).value
        self.max_yaw = self.declare_parameter('max_yaw_rate', 0.55).value
        self.timeout_ns = int(self.declare_parameter('source_timeout', 0.24).value * 1e9)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.scan = None
        self.scan_points = None
        self.command = None
        self.command_ns = None
        self.permit_ns = None
        self.ready = False
        self.last_x = self.last_yaw = 0.0
        offset = self.declare_parameter('body_height_offset', 0.035).value
        self.body_pose = Pose()
        self.body_pose.position.z = offset
        self.body_pose.orientation.w = 1.0
        self.body_output = self.create_publisher(Pose, '/body_pose', 1) if offset else None
        self.body_started_ns = self.body_sent_ns = None
        self.output = self.create_publisher(Twist, '/cmd_vel', 1)
        self.filtered_scan = self.create_publisher(LaserScan, '/t5/scan', 5)
        self.create_subscription(LaserScan, '/scan', self.update_scan, qos_profile_sensor_data)
        self.create_subscription(Twist, '/t5/cmd_vel_nav', self.update_command, 1)
        self.create_subscription(Bool, '/t5/motion_permit', self.update_permit, 1)
        self.create_subscription(Bool, '/go1_ready', self.update_ready,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(0.025, self.tick)

    def update_ready(self, msg):
        self.ready = msg.data
        if not self.ready:
            self.body_started_ns = self.body_sent_ns = None
            self.revoke_motion()

    def update_permit(self, msg):
        if not msg.data:
            self.revoke_motion()
        elif self.ready:
            self.permit_ns = self.get_clock().now().nanoseconds

    def revoke_motion(self):
        self.permit_ns = self.command = None
        self.last_x = self.last_yaw = 0.0
        self.output.publish(Twist())

    def update_command(self, msg):
        now = self.get_clock().now().nanoseconds
        if self.ready and self.permit_ns is not None and self.fresh(now, self.permit_ns):
            self.command = msg
            self.command_ns = now

    def update_scan(self, msg):
        try:
            mounting = self.tf.lookup_transform('trunk', msg.header.frame_id, Time())
        except TransformException:
            return
        ranges = np.asarray(msg.ranges)
        candidates = np.flatnonzero((ranges >= msg.range_min) & (ranges < 0.46))
        if candidates.size:
            angles = msg.angle_min + msg.angle_increment * candidates
            hits = ranges[candidates]
            x, y = planar_points(mounting, hits * np.cos(angles), hits * np.sin(angles))
            # Gazebo intermittently returns the trunk's own projected sides.
            # Restrict rejection to the physical 0.3762 x 0.0935 m body plus
            # 3 cm range noise; never discard a whole sector or a clipped ray.
            self_hits = (np.abs(x) <= 0.2181) & (np.abs(y) <= 0.07675)
            ranges[candidates[self_hits]] = 0.0  # invalid, not clear-to-max
        self.filtered_scan.publish(msg)
        self.scan = msg

    def fresh(self, now, stamp):
        return -30_000_000 <= now - stamp <= self.timeout_ns

    def candidate(self):
        now = self.get_clock().now().nanoseconds
        if self.permit_ns is None or not self.fresh(now, self.permit_ns):
            self.permit_ns = self.command = None
            return 0.0, 0.0
        if not self.ready or self.command is None or not self.fresh(now, self.command_ns):
            return 0.0, 0.0
        vx, wz = self.command.linear.x, self.command.angular.z
        if not math.isfinite(vx) or not math.isfinite(wz) or (not vx and not wz):
            return 0.0, 0.0
        if self.scan is None:
            self.command = None
            return 0.0, 0.0
        stamp = Time.from_msg(self.scan.header.stamp)
        if not self.fresh(now, stamp.nanoseconds):
            self.command = None
            return 0.0, 0.0
        try:
            pose = self.tf.lookup_transform('odom', 'trunk', Time())
            if not self.fresh(now, Time.from_msg(pose.header.stamp).nanoseconds):
                self.command = None
                return 0.0, 0.0
        except TransformException:
            self.command = None
            return 0.0, 0.0

        cached = self.scan_points
        if cached is not None and not self.fresh(now, cached[0]):
            cached = self.scan_points = None
        if cached is None or stamp.nanoseconds > cached[0]:
            # LaserScan can arrive before odom has a transform that brackets it.
            # Keep the previous transformed scan while it is still fresh.
            try:
                origin = self.tf.lookup_transform('odom', self.scan.header.frame_id, stamp)
            except TransformException:
                origin = None
            if origin is not None:
                ranges = np.asarray(self.scan.ranges)
                too_close = np.isneginf(ranges)
                valid = ((ranges >= self.scan.range_min) & (ranges < self.scan.range_max)) | too_close
                if not (valid.any() or (ranges == self.scan.range_max).any() or np.isposinf(ranges).any()):
                    self.scan_points = self.command = None
                    return 0.0, 0.0
                angles = self.scan.angle_min + self.scan.angle_increment * np.flatnonzero(valid)
                hits = ranges[valid]
                # Gazebo saturates rays closer than range_min; the guaranteed
                # bound starts at the sensor, not at the far end of the ray.
                hits[np.isneginf(hits)] = 0.0
                cached = self.scan_points = (
                    stamp.nanoseconds, *planar_points(origin, hits * np.cos(angles), hits * np.sin(angles)),
                )
        if cached is None:
            self.command = None
            return 0.0, 0.0

        p, q = pose.transform.translation, pose.transform.rotation
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        _, x, y = cached
        dx, dy = x - p.x, y - p.y
        c, s = math.cos(yaw), math.sin(yaw)
        target_x = min(max(vx, 0.0), self.max_x)
        target_w = min(max(wz, -self.max_yaw), self.max_yaw)
        # Keep curvature while reducing combined translation/rotation demand
        # on CHAMP. Fast arcing steps can strike the floor with a rear calf.
        arc_speed = max(0.08, 0.20 - 0.67 * abs(target_w))
        if target_x > arc_speed:
            target_w *= arc_speed / target_x
            target_x = arc_speed
        speed = min(target_x, self.last_x + 0.25 * 0.025)
        turn = min(max(target_w, self.last_yaw - 0.9 * 0.025), self.last_yaw + 0.9 * 0.025)
        if not stopping_clear(c * dx + s * dy, -s * dx + c * dy, speed, turn,
                              self.front, self.rear, self.side):
            return 0.0, 0.0
        return speed, turn

    def body_can_walk(self, now):
        if not self.ready:
            return False
        if self.body_output is None:
            return True
        if not self.body_output.get_subscription_count():
            self.body_started_ns = self.body_sent_ns = None
            return False
        if self.body_sent_ns is None or now < self.body_sent_ns:
            self.body_started_ns = now
        if self.body_sent_ns is None or not 0 <= now - self.body_sent_ns < 200_000_000:
            self.body_output.publish(self.body_pose)
            self.body_sent_ns = now
        # Let CHAMP establish the standing height before taking its first step.
        return now - self.body_started_ns >= 750_000_000

    def tick(self):
        if self.body_can_walk(self.get_clock().now().nanoseconds):
            self.last_x, self.last_yaw = self.candidate()
        else:
            self.last_x = self.last_yaw = 0.0
        msg = Twist()
        msg.linear.x = self.last_x
        msg.angular.z = self.last_yaw
        self.output.publish(msg)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = CommandGuard()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    try:
        while not stopping and rclpy.ok():
            executor.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        if rclpy.ok():
            node.output.publish(Twist())
            node.output.wait_for_all_acked(Duration(seconds=0.25))
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

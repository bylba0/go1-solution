"""Fail-closed final Twist output for the Gazebo/CHAMP participant."""

import math
import signal
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, Twist
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration, Infinite
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    LivelinessPolicy,
    QoSCompatibility,
    QoSProfile,
    qos_check_compatible,
    qos_profile_sensor_data,
)
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener

FUTURE_TOLERANCE_NS = 30_000_000
BODY_SETTLE_NS = 750_000_000
BODY_UPDATE_NS = 200_000_000
BODY_POSE_CONSUMERS = frozenset({'soft_stand_gate', 'quadruped_controller_node'})
COMMAND_PERIOD_S = 0.025
NEUTRAL_WALK_NS = 4_000_000_000
NEUTRAL_CYCLE_NS = 5_000_000_000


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
        self.neutral_max_x = self.declare_parameter('neutral_max_forward_speed', 0.12).value
        self.neutral_max_yaw = self.declare_parameter('neutral_max_yaw_rate', 0.35).value
        self.neutral_arc_yaw = self.declare_parameter('neutral_max_arc_yaw_rate', 0.16).value
        if not all(math.isfinite(limit) and limit >= 0
                   for limit in (self.neutral_max_x, self.neutral_max_yaw, self.neutral_arc_yaw)):
            raise ValueError('Neutral gait speed limits must be finite and nonnegative')
        self.timeout_ns = int(self.declare_parameter('source_timeout', 0.24).value * 1e9)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.scans = deque(maxlen=32)
        self.scan_stamp_ns = None
        self.scan_points = None
        self.slam_scan_after_ns = None
        self.command = None
        self.command_ns = None
        self.permit_ns = None
        self.ready = False
        self.gait_start_ns = None
        self.last_x = self.last_yaw = 0.0
        offset = self.declare_parameter('body_height_offset', 0.035).value
        self.body_pose = Pose()
        self.body_pose.position.z = offset
        self.body_pose.orientation.w = 1.0
        # Use the effective DDS defaults when comparing discovered endpoints.
        self.body_qos = QoSProfile(depth=1, deadline=Infinite, liveliness=LivelinessPolicy.AUTOMATIC,
                                   liveliness_lease_duration=Infinite)
        self.body_output = self.create_publisher(Pose, '/body_pose', self.body_qos) if offset else None
        self.body_link = None
        self.body_started_ns = self.body_sent_ns = None
        self.body_match_count = 0
        self.body_graph_checked_ns = None
        self.body_consumers = frozenset()
        self.walk_enabled = False
        self.output = self.create_publisher(Twist, '/cmd_vel', 1)
        self.filtered_scan = self.create_publisher(LaserScan, '/t5/scan', 5)
        self.create_subscription(LaserScan, '/scan', self.update_scan, qos_profile_sensor_data)
        self.create_subscription(Twist, '/t5/cmd_vel_nav', self.update_command, 1)
        self.create_subscription(Bool, '/t5/motion_permit', self.update_permit, 1)
        self.create_subscription(Bool, '/go1_ready', self.update_ready,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.clock_jump = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1), on_clock_change=True),
            post_callback=self.reset_on_clock_jump,
        )
        self.create_timer(COMMAND_PERIOD_S, self.tick)

    def reset_on_clock_jump(self, _jump):
        self.scans.clear()
        self.scan_stamp_ns = self.scan_points = None
        self.slam_scan_after_ns = None
        self.tf.clear()
        self.body_started_ns = self.body_sent_ns = None
        self.body_graph_checked_ns = None
        self.walk_enabled = False
        self.revoke_motion()

    def update_ready(self, msg):
        self.ready = msg.data
        if not self.ready:
            self.body_started_ns = self.body_sent_ns = None
            self.slam_scan_after_ns = None
            self.walk_enabled = False
            self.revoke_motion()

    def update_permit(self, msg):
        if not msg.data:
            self.revoke_motion()
        elif self.walk_enabled:
            self.permit_ns = self.get_clock().now().nanoseconds

    def revoke_motion(self):
        self.permit_ns = self.command = self.command_ns = None
        self.gait_start_ns = None
        self.last_x = self.last_yaw = 0.0
        self.output.publish(Twist())

    def update_command(self, msg):
        now = self.get_clock().now().nanoseconds
        if self.walk_enabled and self.permit_ns is not None and self.fresh(now, self.permit_ns):
            self.command = msg
            self.command_ns = now

    def update_scan(self, msg):
        stamp = Time.from_msg(msg.header.stamp)
        stamp_ns = stamp.nanoseconds
        age_ns = self.get_clock().now().nanoseconds - stamp_ns
        # /clock delivery can lag the sensor callback. Buffer bounded lookahead
        # while leaving the tighter freshness check in the motion decision.
        if stamp_ns == 0 or not -max(self.timeout_ns, FUTURE_TOLERANCE_NS) <= age_ns <= self.timeout_ns:
            return
        if self.scan_stamp_ns is not None and stamp_ns <= self.scan_stamp_ns:
            return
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
        # Initialize SLAM from scans captured after readiness and stance settling.
        # Keep processing raw scans for motion safety independently of SLAM.
        if self.slam_scan_after_ns is not None and stamp_ns >= self.slam_scan_after_ns:
            self.filtered_scan.publish(msg)
        self.scan_stamp_ns = stamp_ns
        too_close = np.isneginf(ranges)
        valid = ((ranges >= msg.range_min) & (ranges < msg.range_max)) | too_close
        if not (valid.any() or (ranges == msg.range_max).any() or np.isposinf(ranges).any()):
            # A bad new scan invalidates older scans even before its TF arrives.
            self.scans.clear()
            self.scan_points = None
            return
        angles = msg.angle_min + msg.angle_increment * np.flatnonzero(valid)
        hits = ranges[valid]
        # A saturated near ray starts at the sensor, not at the far end of the ray.
        hits[np.isneginf(hits)] = 0.0
        self.scans.append((stamp, msg.header.frame_id, hits * np.cos(angles), hits * np.sin(angles)))

    def fresh(self, now, stamp):
        return -FUTURE_TOLERANCE_NS <= now - stamp <= self.timeout_ns

    def current_scan_points(self, now):
        cached = self.scan_points
        if cached is not None and not self.fresh(now, cached[0]):
            cached = self.scan_points = None
        # A scan can arrive before odometry brackets its timestamp. Use the
        # newest fresh scan with an exact-time transform, without going back
        # behind a scan that has already been checked.
        for stamp, frame, x, y in reversed(self.scans):
            stamp_ns = stamp.nanoseconds
            if cached is not None and stamp_ns <= cached[0]:
                break
            if not self.fresh(now, stamp_ns):
                continue
            try:
                origin = self.tf.lookup_transform('odom', frame, stamp)
            except TransformException:
                continue
            cached = self.scan_points = (stamp_ns, *planar_points(origin, x, y))
            break
        return cached

    def neutral_target(self, vx, wz):
        forward_ratio = vx / self.neutral_max_x if self.neutral_max_x else 0.0
        if not self.neutral_max_x:
            vx = 0.0
        yaw_limit = self.neutral_arc_yaw if vx > 0.015 else self.neutral_max_yaw
        yaw_ratio = abs(wz) / yaw_limit if yaw_limit else 0.0
        ratio = max(1.0, forward_ratio, yaw_ratio)
        return vx / ratio, wz / ratio if yaw_limit else 0.0, yaw_limit

    def neutral_resting(self, now, target_x):
        # A pivot can continue without resetting the forward duty cycle.
        if target_x <= 0.002:
            return False
        if self.gait_start_ns is None or now - self.gait_start_ns >= NEUTRAL_CYCLE_NS:
            self.gait_start_ns = now
        return now - self.gait_start_ns >= NEUTRAL_WALK_NS

    def candidate(self, now):
        if self.permit_ns is None or not self.fresh(now, self.permit_ns):
            self.permit_ns = self.command = None
            return 0.0, 0.0
        if not self.ready or self.command is None or not self.fresh(now, self.command_ns):
            return 0.0, 0.0
        vx, wz = self.command.linear.x, self.command.angular.z
        if not math.isfinite(vx) or not math.isfinite(wz) or (not vx and not wz):
            return 0.0, 0.0
        if not self.scans:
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

        cached = self.current_scan_points(now)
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
        forward_ramp, yaw_ramp = 0.25, 0.9
        yaw_enabled = True
        if not self.body_consumers:
            target_x, target_w, yaw_limit = self.neutral_target(target_x, target_w)
            if self.neutral_resting(now, target_x):
                return 0.0, 0.0
            forward_ramp, yaw_ramp = 0.12, 0.6
            yaw_enabled = yaw_limit > 0.0
        speed = min(target_x, self.last_x + forward_ramp * COMMAND_PERIOD_S)
        yaw_step = yaw_ramp * COMMAND_PERIOD_S
        turn = min(max(target_w, self.last_yaw - yaw_step), self.last_yaw + yaw_step) if yaw_enabled else 0.0
        if not stopping_clear(c * dx + s * dy, -s * dx + c * dy, speed, turn,
                              self.front, self.rear, self.side):
            return 0.0, 0.0
        return speed, turn

    def body_subscribers(self, now):
        matched = self.body_output.get_subscription_count()
        if not matched:
            self.body_graph_checked_ns = None
            self.body_consumers = frozenset()
        elif (matched != self.body_match_count or self.body_graph_checked_ns is None
              or now - self.body_graph_checked_ns >= BODY_UPDATE_NS):
            endpoints = self.get_subscriptions_info_by_topic(self.body_output.topic_name)
            # A topic echo is matched by DDS but does not apply the pose.
            self.body_consumers = frozenset(
                bytes(endpoint.endpoint_gid) for endpoint in endpoints
                if endpoint.node_name in BODY_POSE_CONSUMERS
                and endpoint.topic_type == 'geometry_msgs/msg/Pose'
                and qos_check_compatible(self.body_qos, endpoint.qos_profile)[0] == QoSCompatibility.OK
            )
            self.body_graph_checked_ns = now
        self.body_match_count = matched
        return bool(matched), self.body_consumers

    def body_can_walk(self, now):
        if not self.ready:
            return False
        if self.body_output is None:
            return True
        link = self.body_subscribers(now)
        if self.body_started_ns is None or link != self.body_link:
            self.body_link = link
            self.body_started_ns = now
            self.body_sent_ns = None
            self.slam_scan_after_ns = None
            self.revoke_motion()
        if self.body_match_count and (self.body_sent_ns is None or now - self.body_sent_ns >= BODY_UPDATE_NS):
            self.body_output.publish(self.body_pose)
            self.body_sent_ns = now
        # Allow discovery at startup and settle after the pose link changes.
        # A disconnected consumer could retain the last pose; use neutral
        # limits until a known pose consumer is present again.
        return now - self.body_started_ns >= BODY_SETTLE_NS

    def tick(self):
        now = self.get_clock().now().nanoseconds
        self.walk_enabled = self.body_can_walk(now)
        if self.walk_enabled:
            if self.slam_scan_after_ns is None:
                self.slam_scan_after_ns = now
            self.last_x, self.last_yaw = self.candidate(now)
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

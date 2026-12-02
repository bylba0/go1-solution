"""Deterministic command-guard tests with ROS messages, clock and tf2 buffer."""

import time
import unittest
from types import SimpleNamespace

try:
    import rclpy
except ModuleNotFoundError as exc:
    raise unittest.SkipTest('ROS Humble is required for CommandGuard tests') from exc

from geometry_msgs.msg import Pose, TransformStamped, Twist
from go1_t5.cmd_guard import CommandGuard
from rclpy.clock import ClockType
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool


def at_ms(milliseconds):
    return Time(nanoseconds=int(milliseconds * 1_000_000), clock_type=ClockType.ROS_TIME)


def transform(parent, child, milliseconds):
    msg = TransformStamped()
    msg.header.stamp = at_ms(milliseconds).to_msg()
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.rotation.w = 1.0
    return msg


class PublisherProbe:
    topic_name = '/body_pose'

    def __init__(self, subscribers=0):
        self.subscribers = subscribers
        self.messages = []

    def get_subscription_count(self):
        return self.subscribers

    def publish(self, msg):
        self.messages.append(msg)


class CommandGuardTest(unittest.TestCase):
    def make_guard(self, *, offset=0.0, subscribers=0, gait_limits=None, ready=True):
        args = [
            '--ros-args', '-p', 'use_sim_time:=true', '-p', f'body_height_offset:={offset}',
        ]
        if gait_limits is not None:
            for name, value in zip(('forward_speed', 'yaw_rate', 'arc_yaw_rate'), gait_limits):
                args.extend(['-p', f'neutral_max_{name}:={value}'])
        rclpy.init(args=args)
        self.addCleanup(rclpy.try_shutdown)
        self.guard = CommandGuard()
        self.addCleanup(self.guard.destroy_node)
        self.guard.output = self.output = PublisherProbe()
        self.guard.filtered_scan = self.filtered_scan = PublisherProbe()
        if offset:
            self.guard.body_output = self.body = PublisherProbe()
            self.guard.get_subscriptions_info_by_topic = lambda _topic: self.body_endpoints
            self.match_body_subscriber('soft_stand_gate' if subscribers else None)
        self.clock(2000)
        self.set_mounting()
        self.guard.update_ready(Bool(data=ready))
        self.guard.tick()

    def match_body_subscriber(self, node_name):
        self.body.subscribers = int(node_name is not None)
        self.body_endpoints = [] if node_name is None else [SimpleNamespace(
            node_name=node_name, topic_type='geometry_msgs/msg/Pose', qos_profile=self.guard.body_qos,
            endpoint_gid=bytes(16),
        )]

    def clock(self, milliseconds):
        self.guard.get_clock().set_ros_time_override(at_ms(milliseconds))

    def set_mounting(self):
        self.guard.tf.set_transform_static(transform('trunk', 'laser', 0), 'fixture')

    def odom(self, milliseconds):
        self.guard.tf.set_transform(transform('odom', 'trunk', milliseconds), 'fixture')

    def scan(self, milliseconds, distance=2.0):
        scan = LaserScan()
        scan.header.frame_id = 'laser'
        scan.header.stamp = at_ms(milliseconds).to_msg()
        scan.range_min = 0.1
        scan.range_max = 10.0
        scan.ranges = [distance]
        self.guard.update_scan(scan)

    def command(self, *, permit=True, x=0.2, yaw=0.0):
        if permit:
            self.guard.update_permit(Bool(data=True))
        msg = Twist()
        msg.linear.x = x
        msg.angular.z = yaw
        self.guard.update_command(msg)

    def output_twist(self):
        self.guard.tick()
        msg = self.output.messages[-1]
        return msg.linear.x, msg.angular.z

    def clear_inputs(self, milliseconds):
        self.clock(milliseconds)
        self.odom(milliseconds)
        self.scan(milliseconds)

    def motion_at(self, milliseconds, *, x=0.2, yaw=0.0):
        self.clear_inputs(milliseconds)
        self.command(x=x, yaw=yaw)
        return self.output_twist()

    def test_scans_at_20_hz_with_tf_always_17_ms_behind(self):
        self.make_guard()
        speeds = []
        for now in range(2000, 2600, 50):
            self.clock(now)
            self.odom(now - 17)
            self.scan(now)
            self.command()
            speeds.append(self.output_twist()[0])
        self.assertEqual(speeds[0], 0.0)
        self.assertTrue(all(speed > 0.0 for speed in speeds[1:]), speeds)
        self.assertEqual(len(self.filtered_scan.messages), 12)

    def test_buffers_bounded_clock_lag_without_using_future_scan(self):
        self.make_guard()
        self.clear_inputs(2000)
        self.scan(3000, 0.27)  # Reject a distant future stamp entirely.
        self.scan(2050, 0.27)
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)  # Keep the previous fresh scan.

        self.clock(2050)
        self.odom(2050)
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))  # Now the buffered obstacle is eligible.
        self.assertEqual(len(self.filtered_scan.messages), 2)

    def test_slam_starts_with_post_settle_capture_without_motion_permit(self):
        self.make_guard(offset=0.035, subscribers=1, ready=False)
        self.odom(2000)
        self.scan(2000, 0.27)
        stamp, x, _ = self.guard.current_scan_points(at_ms(2000).nanoseconds)
        self.assertEqual(stamp, at_ms(2000).nanoseconds)
        self.assertAlmostEqual(x[0], 0.27)
        self.assertEqual(self.filtered_scan.messages, [])

        self.guard.update_ready(Bool(data=True))
        self.guard.tick()
        self.assertAlmostEqual(self.body.messages[-1].position.z, 0.035)
        self.clock(2749)
        self.guard.tick()
        self.scan(2725)
        self.assertEqual(self.filtered_scan.messages, [])

        self.clock(2750)
        self.guard.tick()
        self.scan(2749)  # Delayed capture from just before the gate opened.
        self.assertEqual(self.guard.scans[-1][0].nanoseconds, at_ms(2749).nanoseconds)
        self.assertEqual(self.filtered_scan.messages, [])
        self.scan(2750)
        self.assertEqual([msg.header.stamp for msg in self.filtered_scan.messages], [at_ms(2750).to_msg()])
        self.assertIsNone(self.guard.permit_ns)

    def test_slam_scan_gate_rearms_on_not_ready_and_clock_rewind(self):
        self.make_guard(offset=0.035)
        self.clock(2750)
        self.guard.tick()
        self.scan(2750)
        self.assertEqual(len(self.filtered_scan.messages), 1)

        self.guard.update_ready(Bool(data=False))
        self.clock(2800)
        self.scan(2800)
        self.assertEqual(len(self.filtered_scan.messages), 1)
        self.guard.update_ready(Bool(data=True))
        self.guard.tick()
        self.clock(3550)
        self.guard.tick()
        self.scan(3549)
        self.assertEqual(len(self.filtered_scan.messages), 1)
        self.scan(3550)
        self.assertEqual(len(self.filtered_scan.messages), 2)

        self.clock(3548)
        self.guard.tick()
        self.scan(3548)
        self.assertEqual(self.guard.scans[-1][0].nanoseconds, at_ms(3548).nanoseconds)
        self.assertEqual(len(self.filtered_scan.messages), 2)
        self.clock(4298)
        self.guard.tick()
        self.scan(4297)
        self.assertEqual(len(self.filtered_scan.messages), 2)
        self.scan(4298)
        self.assertEqual(len(self.filtered_scan.messages), 3)

    def test_slam_scan_gate_rearms_when_body_pose_consumer_connects_late(self):
        self.make_guard(offset=0.035)
        self.clock(2750)  # Neutral startup settles before any scan arrives.
        self.guard.tick()

        self.match_body_subscriber('soft_stand_gate')
        self.clock(2775)
        self.guard.tick()
        self.assertAlmostEqual(self.body.messages[-1].position.z, 0.035)
        self.scan(2774)  # Captured in neutral stance, delivered after the raise.
        self.assertEqual(self.guard.scans[-1][0].nanoseconds, at_ms(2774).nanoseconds)
        self.assertEqual(self.filtered_scan.messages, [])

        self.clock(3524)
        self.guard.tick()
        self.scan(3500)
        self.assertEqual(self.filtered_scan.messages, [])
        self.clock(3525)
        self.guard.tick()
        self.scan(3524)
        self.assertEqual(self.filtered_scan.messages, [])
        self.scan(3525)
        self.assertEqual([msg.header.stamp for msg in self.filtered_scan.messages], [at_ms(3525).to_msg()])

        self.match_body_subscriber(None)  # An established stream pauses on loss, too.
        self.clock(3550)
        self.guard.tick()
        self.scan(3550)
        self.assertEqual(len(self.filtered_scan.messages), 1)

    def test_stops_for_missing_permit_and_stale_sensor_inputs(self):
        self.make_guard()
        self.clear_inputs(2000)
        self.command(permit=False)
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)

        # Fresh odometry and command, but only old scan data.
        self.clock(2241)
        self.odom(2241)
        self.scan(2000)
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))

        # A fresh scan without an exact-time transform cannot reuse stale points.
        self.clock(2250)
        self.scan(2250)
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))

        # Fresh scan and command, but stale latest odometry.
        self.clock(2482)
        self.scan(2482)
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))

        self.clear_inputs(2490)
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)
        self.guard.update_permit(Bool(data=False))
        self.assertEqual(self.output.messages[-1].linear.x, 0.0)
        self.command(permit=False)
        self.assertEqual(self.output_twist(), (0.0, 0.0))

    def test_expired_permit_or_navigation_command_cannot_move(self):
        self.make_guard()
        self.clear_inputs(2000)
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)
        self.clear_inputs(2241)
        self.command(permit=False)
        self.assertEqual(self.output_twist(), (0.0, 0.0))

        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)
        self.clear_inputs(2482)
        self.guard.update_permit(Bool(data=True))
        self.assertEqual(self.output_twist(), (0.0, 0.0))

    def test_newest_transformable_obstacle_stops_without_scan_regression(self):
        self.make_guard()
        self.clear_inputs(2000)
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)

        # The obstacle is in a newer scan whose TF has not arrived yet.
        self.clock(2050)
        self.odom(2033)
        self.scan(2050, 0.27)
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)
        self.clock(2067)
        self.odom(2050)
        self.scan(2049)  # Delayed clear scan cannot replace the obstacle scan.
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.assertEqual(len(self.filtered_scan.messages), 2)

        self.clear_inputs(2100)
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)
        self.clock(2150)
        self.odom(2133)
        self.scan(2150, float('nan'))
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))

    def test_startup_without_body_subscriber_then_late_raise(self):
        self.make_guard(offset=0.035)
        for now in (2000, 2500, 2749):
            self.clear_inputs(now)
            self.command()
            self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.clear_inputs(2750)
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)
        self.assertEqual(self.body.messages, [])

        self.match_body_subscriber('soft_stand_gate')
        self.clear_inputs(2800)
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.assertAlmostEqual(self.body.messages[-1].position.z, 0.035)
        self.clear_inputs(3549)
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.clear_inputs(3550)
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)

    def test_loss_of_raised_pose_subscriber_stops_until_resettled(self):
        self.make_guard(offset=0.035, subscribers=1, gait_limits=(0.12, 0.12, 0.06))
        self.clear_inputs(2750)
        self.output_twist()
        for now in range(2775, 3000, 25):
            self.clear_inputs(now)
            self.command(x=0.0, yaw=0.5)
            _, yaw = self.output_twist()
        self.assertGreater(yaw, 0.12)

        self.match_body_subscriber(None)
        for now in (3000, 3749, 3750):
            self.clear_inputs(now)
            self.command()
            self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.command(permit=False)
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)

        self.match_body_subscriber('quadruped_controller_node')
        for now in (4700, 5449, 5450):
            self.clear_inputs(now)
            self.command()
            self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.command(permit=False)
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.guard.update_permit(Bool(data=True))
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.command(permit=False)
        self.assertGreater(self.output_twist()[0], 0.0)

    def test_passive_body_observer_gets_pose_but_uses_neutral_limits(self):
        self.make_guard(offset=0.035, gait_limits=(0.12, 0.12, 0.06))
        self.clear_inputs(2750)
        self.output_twist()
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)

        self.match_body_subscriber('_ros2cli_echo_body_pose')
        self.clear_inputs(2800)
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.assertAlmostEqual(self.body.messages[-1].position.z, 0.035)
        self.clear_inputs(3550)
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        for now in range(3575, 3850, 25):
            self.clear_inputs(now)
            self.command(x=0.0, yaw=0.5)
            _, yaw = self.output_twist()
            self.assertGreater(yaw, 0.0)
            self.assertLessEqual(yaw, 0.12)

        self.match_body_subscriber(None)
        for now in (3850, 4599, 4600):
            self.clear_inputs(now)
            self.command()
            self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)

    def test_only_known_pose_consumer_enables_raised_limits_on_ros_graph(self):
        rclpy.init()
        self.addCleanup(rclpy.try_shutdown)
        guard = CommandGuard()
        self.addCleanup(guard.destroy_node)
        observer = Node('ros2cli_echo_body_pose')
        self.addCleanup(observer.destroy_node)
        consumer = Node('soft_stand_gate')
        self.addCleanup(consumer.destroy_node)

        def wait_until(condition):
            deadline = time.monotonic() + 2.0
            while not condition():
                self.assertLess(time.monotonic(), deadline, 'DDS graph did not converge')
                time.sleep(0.01)

        observer.create_subscription(Pose, '/body_pose', lambda _msg: None, 10)
        wait_until(lambda: guard.body_output.get_subscription_count() == 1)
        self.assertEqual(guard.body_subscribers(time.monotonic_ns()), (True, frozenset()))
        consumer.create_subscription(Pose, '/body_pose', lambda _msg: None, 10)
        wait_until(lambda: guard.body_output.get_subscription_count() == 2)
        wait_until(lambda: len(guard.body_subscribers(time.monotonic_ns())[1]) == 1)

    def test_clock_rewind_revokes_motion_and_drops_old_scan_and_tf(self):
        self.make_guard()
        self.clear_inputs(2050)
        self.command()
        self.assertGreater(self.output_twist()[0], 0.0)

        # This small rewind would leave all old inputs inside freshness tolerances.
        self.clock(2049)
        self.assertEqual(self.output.messages[-1].linear.x, 0.0)
        self.output_twist()
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))

        self.scan(2049)
        self.command()
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        self.odom(2049)
        self.command(permit=False)
        self.assertGreater(self.output_twist()[0], 0.0)

    def test_neutral_scales_curvature_after_original_arc_bound(self):
        self.make_guard()
        for now in range(2000, 2800, 25):
            linear, yaw = self.motion_at(now, x=0.0, yaw=0.5)
        self.assertEqual(linear, 0.0)
        self.assertAlmostEqual(yaw, 0.35)
        linear, yaw = self.motion_at(2800, x=0.1, yaw=0.5)
        self.assertAlmostEqual(linear, 0.003)
        self.assertAlmostEqual(yaw, 0.335)
        for now in range(2825, 3350, 25):
            linear, yaw = self.motion_at(now, x=0.1, yaw=0.5)
        # The original arc bound yields (0.08, 0.40); scale both by 2.5.
        self.assertAlmostEqual(linear, 0.032)
        self.assertAlmostEqual(yaw, 0.16)

    def test_neutral_forward_rest_boundaries_and_zero_restart(self):
        self.make_guard()
        speeds = {now: self.motion_at(now)[0] for now in range(2000, 7050, 25)}
        self.assertAlmostEqual(speeds[2000], 0.003)
        self.assertTrue(all(speeds[now] > 0.0 for now in range(2000, 6000, 25)))
        self.assertAlmostEqual(speeds[5975], 0.12)
        self.assertTrue(all(speeds[now] == 0.0 for now in range(6000, 7000, 25)))
        self.assertAlmostEqual(speeds[7000], 0.003)

    def test_explicit_revocation_restarts_neutral_pulse(self):
        self.make_guard()
        for now in range(2000, 4000, 25):
            self.motion_at(now, yaw=0.5)
        self.guard.update_permit(Bool(data=False))
        self.assertEqual(self.output.messages[-1], Twist())
        self.assertEqual(self.output_twist(), (0.0, 0.0))
        linear, yaw = self.motion_at(4000, yaw=0.5)
        self.assertAlmostEqual(linear, 0.003)
        self.assertAlmostEqual(yaw, 0.015)
        for now in range(4025, 6025, 25):
            linear, _ = self.motion_at(now)
        self.assertGreater(linear, 0.0)  # The old pulse would rest at 6000 ms.
        self.assertEqual(self.motion_at(8000), (0.0, 0.0))

    def test_short_dropouts_and_pivots_do_not_postpone_neutral_rest(self):
        self.make_guard()
        stops = {2500, 3250, 4000, 4750}
        speeds = {}
        for now in range(2000, 7025, 25):
            if now == 2500:
                speeds[now] = self.motion_at(now, x=0.0)
            elif now in (3250, 4000, 4750):
                self.clock(now)
                if now == 4750:
                    self.guard.tf.clear()
                else:
                    self.odom(now)
                self.scan(now, {3250: float('nan'), 4000: 0.27, 4750: 2.0}[now])
                self.command()
                speeds[now] = self.output_twist()
            elif now == 5500:
                speeds[now] = self.motion_at(now, x=0.001)
            elif now in (5750, 6250):
                speeds[now] = self.motion_at(now, x=0.0, yaw=0.5)
            else:
                speeds[now] = self.motion_at(now)
        for instant in stops:
            with self.subTest(instant=instant):
                self.assertEqual(speeds[instant], (0.0, 0.0))
                self.assertAlmostEqual(speeds[instant + 25][0], 0.003)
        self.assertEqual(speeds[5500], (0.001, 0.0))
        for instant in (5750, 6250):
            self.assertEqual(speeds[instant], (0.0, 0.015))
        self.assertGreater(speeds[5975][0], 0.0)
        self.assertTrue(all(speeds[now] == (0.0, 0.0) for now in range(6000, 7000, 25) if now != 6250))
        self.assertAlmostEqual(speeds[7000][0], 0.003)

    def test_zero_neutral_caps_disable_the_axes(self):
        self.make_guard(gait_limits=(0.0, 0.0, 0.0))
        self.assertEqual(self.motion_at(2000, yaw=0.5), (0.0, 0.0))


if __name__ == '__main__':
    unittest.main()

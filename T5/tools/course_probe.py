"""Local evaluator only: send a real Judge-style Action and measure public GT."""

import argparse
import json
import math
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def pose_sample(msg):
    p = msg.pose.pose
    return Time.from_msg(msg.header.stamp).nanoseconds * 1e-9, p.position.x, p.position.y, yaw(p.orientation)


class Probe(Node):
    def __init__(self, args):
        super().__init__('t5_local_judge')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.args = args
        self.truth = None
        self.odom = None
        self.vel = None
        self.ids = set()
        self.detections = 0
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.create_subscription(Odometry, '/odom/ground_truth', self.on_truth, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Twist, '/cmd_vel', self.on_vel, qos_profile_sensor_data)
        self.create_subscription(String, '/aruco/detections', self.on_ids, 5)
        self.client = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.lifecycle = self.create_client(GetState, '/bt_navigator/get_state')

    def on_truth(self, msg):
        self.truth = pose_sample(msg)

    def on_odom(self, msg):
        self.odom = pose_sample(msg)

    def on_vel(self, msg):
        self.vel = msg.linear.x, msg.angular.z

    def on_ids(self, msg):
        try:
            data = json.loads(msg.data)
        except (ValueError, RecursionError):
            return
        ids = data.get('ids') if isinstance(data, dict) else None
        if isinstance(ids, list) and all(type(marker_id) is int for marker_id in ids):
            self.ids.update(ids)
            self.detections += 1

    def error(self):
        _, x, y, heading = self.truth
        difference = math.radians(self.args.yaw_deg) - heading
        return math.hypot(self.args.x - x, self.args.y - y), abs(math.degrees(math.atan2(math.sin(difference), math.cos(difference))))

    def report(self, elapsed, **extra):
        xy, angle = self.error()
        try:
            transform = self.tf.lookup_transform('map', 'trunk', Time()).transform
            map_pose = (transform.translation.x, transform.translation.y, yaw(transform.rotation))
        except TransformException:
            map_pose = None
        print(json.dumps({
            'sim_elapsed': round(elapsed, 2), 'ground_truth': self.truth[1:],
            'sim_time': self.truth[0],
            'action_start_sim_time': self.action_start_sim_time,
            'map_pose': map_pose,
            'odom': self.odom[1:] if self.odom else None, 'cmd_vel': self.vel,
            'xy_error': round(xy, 4), 'yaw_error_deg': round(angle, 3),
            'ids_reported': sorted(self.ids), 'detection_messages': self.detections,
            **extra,
        }), flush=True)

    def run(self):
        end = time.monotonic() + 80
        pending = None
        next_query = 0.0
        active = False
        while not (active and self.client.server_is_ready() and self.truth and self.odom):
            now = time.monotonic()
            if now >= end:
                raise RuntimeError(f'not ready: lifecycle active={active}, Action={self.client.server_is_ready()}, '
                                   f'GT={bool(self.truth)}, odom={bool(self.odom)}')
            if pending is not None and pending.done():
                active = pending.result().current_state.id == State.PRIMARY_STATE_ACTIVE
                pending = None
            if not active and pending is None and now >= next_query and self.lifecycle.service_is_ready():
                pending = self.lifecycle.call_async(GetState.Request())
                next_query = now + 0.25
            rclpy.spin_once(self, timeout_sec=0.2)
        start_time = self.truth[0]
        self.action_start_sim_time = start_time
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        aruco_start_ns = self.get_clock().now().nanoseconds
        goal.pose.header.stamp = Time(nanoseconds=aruco_start_ns).to_msg()
        goal.pose.pose.position.x = self.args.x
        goal.pose.pose.position.y = self.args.y
        yaw_half = math.radians(self.args.yaw_deg) / 2
        goal.pose.pose.orientation.z = math.sin(yaw_half)
        goal.pose.pose.orientation.w = math.cos(yaw_half)
        future = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10)
        handle = future.result()
        if not handle or not handle.accepted:
            raise RuntimeError('Action did not accept the goal')
        self.ids.clear()
        self.detections = 0
        result = handle.get_result_async()
        end = time.monotonic() + self.args.wall_timeout
        next_report = 0.0
        canceled = False
        timed_out = False
        while not result.done():
            rclpy.spin_once(self, timeout_sec=0.25)
            elapsed = self.truth[0] - start_time
            if elapsed >= next_report:
                self.report(elapsed)
                next_report += 5.0
            if not canceled and self.args.cancel_after is not None and elapsed >= self.args.cancel_after:
                handle.cancel_goal_async()
                canceled = True
            if not timed_out and time.monotonic() >= end:
                timed_out = True
                rclpy.spin_until_future_complete(self, handle.cancel_goal_async(), timeout_sec=5)
                rclpy.spin_until_future_complete(self, result, timeout_sec=5)
                break
        status = result.result().status if result.done() else None
        aruco_end_ns = self.get_clock().now().nanoseconds
        settle_until = self.truth[0] + 0.7
        settle_wall = time.monotonic() + 15
        while self.truth[0] < settle_until and time.monotonic() < settle_wall:
            rclpy.spin_once(self, timeout_sec=0.25)
        xy, angle = self.error()
        # Do not use a stale pre-result sample if ground truth stopped arriving.
        truth_ns = round(self.truth[0] * 1e9)
        terminal_clock_ns = self.get_clock().now().nanoseconds
        # /clock and odometry are independently delivered; GT can lead by one callback.
        clock_lag = terminal_clock_ns - truth_ns
        fresh_truth = status is not None and 0 < aruco_end_ns <= truth_ns and -50_000_000 <= clock_lag <= 150_000_000
        physical_finish = fresh_truth and xy <= 0.5 and angle <= 30
        self.report(self.truth[0] - start_time, action_status=status, physical_finish=physical_finish,
                    wall_timeout=timed_out, aruco_start_ns=aruco_start_ns, aruco_end_ns=aruco_end_ns,
                    terminal_clock_ns=terminal_clock_ns, fresh_terminal_ground_truth=fresh_truth)
        if timed_out:
            return 1
        if canceled:
            return 0 if status == GoalStatus.STATUS_CANCELED and self.vel == (0.0, 0.0) else 1
        return 0 if status == GoalStatus.STATUS_SUCCEEDED and physical_finish else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('x', type=float)
    parser.add_argument('y', type=float)
    parser.add_argument('yaw_deg', type=float)
    parser.add_argument('--cancel-after', type=float, help='relative sim seconds')
    parser.add_argument('--wall-timeout', type=float, default=600)
    args = parser.parse_args()
    rclpy.init(args=[])
    node = Probe(args)
    try:
        return node.run()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())

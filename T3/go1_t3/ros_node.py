"""ROS 2 policy adapter: publishes unchecked targets only to /lowcmd_bare."""

import argparse
import json
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from unitree_go.msg import LowCmd, LowState

from . import policy
from .tracking import CommandTracker, Profile, configure_gait

SENSORS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
MOTOR_COUNT = policy.REORDER.size
SERVO = 0x0A
STATE_TIMEOUT_NS = 100_000_000
TRACKING_COMMAND_TIMEOUT_NS = 500_000_000


def clock_ns(msg):
    return msg.clock.sec * 1_000_000_000 + msg.clock.nanosec


class PolicyNode(Node):
    def __init__(self, walk, tracker=None):
        super().__init__('t3_walk_policy')
        self.walk = walk
        self.tracker = tracker
        self.command = None
        self.state = None
        self.last_step_ns = None
        self.now_ns = self.state_ns = None
        self.command_ns = self.state_tick = None
        self.rewind = False
        self.pub = self.create_publisher(LowCmd, '/lowcmd_bare', 1)
        self.create_subscription(Twist, '/cmd_vel', self.on_velocity, SENSORS)
        self.create_subscription(LowState, '/lowstate', self.on_state, SENSORS)
        self.create_subscription(Clock, '/clock', self.on_clock, SENSORS)

    def on_velocity(self, msg):
        command = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        self.command = np.clip(command, [-5.0, -0.6, -5.0], [5.0, 0.6, 5.0]) if np.isfinite(command).all() else None
        self.command_ns = self.now_ns

    def on_state(self, msg):
        measured_ns = self.now_ns
        if self.tracker is not None:
            if self.now_ns is None or self.rewind:
                return
            # In the public simulator tick and /clock share the simulation epoch.
            age_ms = (self.now_ns // 1_000_000 - msg.tick + (1 << 31)) % (1 << 32) - (1 << 31)
            if not -50 <= age_ms <= STATE_TIMEOUT_NS // 1_000_000:
                return
            if self.state_tick is not None and not 0 < (msg.tick - self.state_tick) % (1 << 32) < (1 << 31):
                return
            self.state_tick = msg.tick
            measured_ns -= age_ms * 1_000_000
        self.state = msg
        self.state_ns = measured_ns

    def reset_tracking(self):
        if self.tracker is not None and self.last_step_ns is not None:
            self.tracker.reset()
            self.walk.history.fill(0)
            self.walk.actions.fill(0)
            self.walk.clocks.fill(0)
            self.walk.phase = 0.
        self.last_step_ns = None

    def on_clock(self, msg):
        now = clock_ns(msg)
        if self.now_ns is not None and now < self.now_ns:
            if self.tracker is not None:
                self.rewind = True
                self.get_logger().error('Simulation clock moved backward; restart tracking Participant')
            self.command = self.command_ns = self.state_ns = self.state_tick = None
            self.reset_tracking()
        self.now_ns = now
        if self.rewind:
            return
        expired = self.tracker is not None and (
            self.command_ns is None or now - self.command_ns >= TRACKING_COMMAND_TIMEOUT_NS)
        if self.state_ns is None or now - self.state_ns > STATE_TIMEOUT_NS or self.command is None or expired:
            self.reset_tracking()
            return
        # Use elapsed time since the previous inference, not missed deadlines.
        # One millisecond of tolerance covers /clock timestamp quantization.
        if self.last_step_ns is not None and now - self.last_step_ns < policy.PERIOD_NS - 1_000_000:
            return
        state = self.state
        q = np.array([m.q for m in state.motor_state[:MOTOR_COUNT]], dtype=np.float32)
        dq = np.array([m.dq for m in state.motor_state[:MOTOR_COUNT]], dtype=np.float32)
        quat = np.asarray(state.imu_state.quaternion, dtype=np.float32)
        if not (np.isfinite(q).all() and np.isfinite(dq).all() and np.isfinite(quat).all()
                and 0.5 < np.linalg.norm(quat) < 1.5):
            self.reset_tracking()
            return
        command = self.command
        if self.tracker is not None:
            dt = policy.PERIOD_NS / 1e9 if self.last_step_ns is None else min(.1, (now - self.last_step_ns) / 1e9)
            gyro = np.asarray(state.imu_state.gyroscope)
            loads = np.asarray(state.foot_force)
            command = np.asarray(self.tracker.step(command, q, dq, quat, gyro, loads, dt))
        self.last_step_ns = now
        target = self.walk.step(q, dq, quat, command)
        out = LowCmd()
        out.head = [0xFE, 0xEF]
        out.level_flag = 0xFF
        for m, q_des in zip(out.motor_cmd, target):
            m.mode, m.q, m.kp, m.kd = SERVO, float(q_des), policy.KP, policy.KD
        self.pub.publish(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights-dir', required=True, type=Path)
    parser.add_argument('--tracking-profile', type=Path)
    args = parser.parse_args()
    walk = policy.WalkPolicy(args.weights_dir)
    tracker = None
    if args.tracking_profile is not None:
        profile = Profile(**json.loads(args.tracking_profile.read_text()))
        configure_gait(walk, profile)
        tracker = CommandTracker(profile)
    rclpy.init()
    executor = SingleThreadedExecutor()
    node = PolicyNode(walk, tracker)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

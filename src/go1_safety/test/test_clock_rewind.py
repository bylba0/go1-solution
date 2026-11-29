"""Exercise a /clock rewind on a live Safety Block over ROS messages."""
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
Clock = pytest.importorskip('rosgraph_msgs.msg').Clock
LowCmd = pytest.importorskip('unitree_go.msg').LowCmd

from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402

from go1_safety.core import HOME_Q, N_MOTORS  # noqa: E402
from go1_safety.node import SafetyBlock  # noqa: E402


@pytest.mark.parametrize('immediate', [True, False])
def test_clock_rewind_holds_last_published_pose(monkeypatch, immediate):
    if not os.environ.get('GO1_MODEL_DIR'):
        here = Path(__file__).resolve()
        if len(here.parents) > 3:
            monkeypatch.setenv('GO1_MODEL_DIR', str(here.parents[3] / 'models/unitree_go1'))
    ns = f'/t2_rewind_{uuid4().hex}'
    clock_topic, bare_topic, safe_topic = (f'{ns}/{t}' for t in ('clock', 'bare', 'safe'))
    rclpy.init(args=[
        '--ros-args', '-r', f'/clock:={clock_topic}',
        '-p', 'use_sim_time:=true', '-p', f'immediate_publish:={str(immediate).lower()}',
        '-p', f'input_topic:={bare_topic}', '-p', f'output_topic:={safe_topic}',
        '-p', 'max_step_deg:=0.03',
    ])
    executor = SingleThreadedExecutor()
    block = probe = None
    try:
        block = SafetyBlock()
        probe = Node('rewind_probe', use_global_arguments=False)
        executor.add_node(block)
        executor.add_node(probe)
        clock_pub = probe.create_publisher(Clock, clock_topic, 10)
        cmd_pub = probe.create_publisher(LowCmd, bare_topic, 10)
        outputs = []
        probe.create_subscription(LowCmd, safe_topic, outputs.append, 100)

        def wait_for(condition, description):
            deadline = time.monotonic() + 5.0
            while not condition():
                assert time.monotonic() < deadline, description
                executor.spin_once(timeout_sec=0.01)

        def publish_clock(ns):
            sample = Clock()
            sample.clock.sec, sample.clock.nanosec = divmod(ns, 1_000_000_000)
            clock_pub.publish(sample)
            wait_for(lambda: block.get_clock().now().nanoseconds == ns, f'/clock did not reach {ns} ns')

        def publish_command(q, tau):
            cmd = LowCmd()
            for motor, position in zip(cmd.motor_cmd, q):
                motor.q, motor.dq, motor.kp, motor.kd, motor.tau = float(position), 0.25, 40.0, 2.0, tau
            cmd_pub.publish(cmd)
            return tuple(float(position) for position in np.asarray(q, dtype=np.float32))

        def field(message, name):
            return tuple(getattr(m, name) for m in message.motor_cmd[:N_MOTORS])

        wait_for(lambda: clock_pub.get_subscription_count() and cmd_pub.get_subscription_count(),
                 'Safety Block subscriptions did not match')
        publish_clock(42_000_000_000)
        target = publish_command(HOME_Q + [0.0, 0.2, -0.2] * 4, 1.0)
        wait_for(lambda: outputs and field(outputs[-1], 'tau') == (1.0,) * N_MOTORS,
                 'pre-rewind command did not start')
        assert field(outputs[-1], 'q') != target, 'test must rewind during a ramp'
        start = len(outputs)
        zero = (0.0,) * N_MOTORS
        # The watchdog cannot expire on this backward jump, even at its minimum 1 ns threshold.
        publish_clock(41_999_999_999)
        wait_for(lambda: len(outputs) > start and field(outputs[-1], 'tau') == zero, 'rewind did not hold')
        first_hold = next(i for i in range(start, len(outputs)) if field(outputs[i], 'tau') == zero)
        stopped_q = field(outputs[first_hold - 1], 'q')
        assert stopped_q != target
        wait_for(lambda: len(outputs) >= first_hold + 10, 'held output stream stopped')
        for output in outputs[first_hold:]:
            assert field(output, 'q') == stopped_q
            assert field(output, 'dq') == field(output, 'tau') == zero

        fresh_target = publish_command(HOME_Q, 2.0)
        wait_for(lambda: (field(outputs[-1], 'q') == fresh_target
                          and field(outputs[-1], 'dq') == (0.25,) * N_MOTORS
                          and field(outputs[-1], 'tau') == (2.0,) * N_MOTORS),
                 'fresh command was not accepted in the new epoch')
    finally:
        executor.shutdown()
        if block is not None:
            block.destroy_node()
        if probe is not None:
            probe.destroy_node()
        rclpy.try_shutdown()

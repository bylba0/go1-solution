"""Exit successfully only once the simulator reports that Go1 is standing."""

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool


def main():
    ready = False

    def update_ready(msg):
        nonlocal ready
        ready = msg.data

    rclpy.init()
    node = rclpy.create_node('t5_wait_for_ready')
    try:
        node.create_subscription(
            Bool, '/go1_ready', update_ready,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        while rclpy.ok() and not ready:
            rclpy.spin_once(node)
        return 0 if ready else 1
    except (KeyboardInterrupt, ExternalShutdownException):
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())

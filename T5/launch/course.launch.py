"""Run T5 against the public ROS 2 simulator interfaces."""

import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node


def _start_odometry_after_ready(odometry):
    def on_exit(event, context):
        if context.is_shutdown:
            return None
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason='T5 readiness listener failed'))]
        return [odometry]

    return on_exit


def generate_launch_description():
    config = Path(get_package_share_directory('go1_t5')) / 'config'
    odom_params = Path(get_package_share_directory('go1_odometry')) / 'config' / 'odometry.yaml'
    nav = str(config / 'nav2.yaml')
    sim_time = {'use_sim_time': True}
    managed = ['controller_server', 'planner_server', 'bt_navigator']
    # Course coordinates start after the soft stand, not at the first IMU sample.
    ready = ExecuteProcess(output='screen', cmd=[sys.executable, '-m', 'go1_t5.wait_for_ready'])
    odometry = Node(
        package='go1_odometry', executable='odometry', name='go1_odometry', output='screen',
        parameters=[str(odom_params), sim_time, {
            'estimator.heading_reference': 'initial', 'stamp_from_sensors': True,
        }],
    )
    processes = [
        ExecuteProcess(
            output='screen',
            cmd=[sys.executable, '-m', f'go1_t5.{module}', '--ros-args', '-p', 'use_sim_time:=true'],
        )
        for module in ('cmd_guard', 'aruco_node')
    ]
    processes.extend([
        Node(package='slam_toolbox', executable='async_slam_toolbox_node',
             name='slam_toolbox', output='screen', parameters=[str(config / 'slam.yaml')]),
        Node(package='nav2_controller', executable='controller_server', name=managed[0],
             output='screen', parameters=[nav], remappings=[('cmd_vel', '/t5/cmd_vel_nav')]),
        Node(package='nav2_planner', executable='planner_server', name=managed[1],
             output='screen', parameters=[nav]),
        Node(package='nav2_bt_navigator', executable='bt_navigator', name=managed[2],
             output='screen', parameters=[nav, {
                 'default_nav_to_pose_bt_xml': str(config / 'navigate_course.xml'),
                 'default_nav_through_poses_bt_xml': str(config / 'navigate_through_poses.xml'),
             }], remappings=[('goal_pose', '/t5/rviz_goal_disabled')]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='t5_lifecycle',
             output='screen', parameters=[sim_time, {'autostart': True, 'node_names': managed}]),
    ])
    handlers = [
        RegisterEventHandler(OnProcessExit(target_action=proc, on_exit=[
            EmitEvent(event=Shutdown(reason='T5 process exited')),
        ]))
        for proc in [odometry, *processes]
    ]
    handlers.append(RegisterEventHandler(OnProcessExit(
        target_action=ready, on_exit=_start_odometry_after_ready(odometry),
    )))
    return LaunchDescription([*handlers, ready, *processes])

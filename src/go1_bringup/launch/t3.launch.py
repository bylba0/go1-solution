"""T3: walking policy (/lowcmd_bare) and shared T2 Safety Block (/lowcmd)."""
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _start_policy(context):
    cmd = [sys.executable, '-m', 'go1_t3.ros_node', '--weights-dir', '/opt/go1/t3/weights']
    profile = LaunchConfiguration('tracking_profile').perform(context)
    if profile:
        cmd.extend(['--tracking-profile', profile])
    return [ExecuteProcess(cmd=cmd, cwd='/opt/go1/t3', output='screen')]


def generate_launch_description():
    t2_launch = Path(get_package_share_directory('go1_bringup')) / 'launch' / 't2.launch.py'
    return LaunchDescription([
        DeclareLaunchArgument('tracking_profile', default_value='',
                              description='Optional experimental tracking profile JSON'),
        RegisterEventHandler(OnProcessExit(on_exit=[
            EmitEvent(event=Shutdown(reason='T3 policy or T2 Safety Block process exited')),
        ])),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(t2_launch))),
        OpaqueFunction(function=_start_policy),
    ])

#!/usr/bin/env python3
"""Measure T3 on the public simulator; never used by Participant or official Judge."""

import argparse
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time


SIM_IMAGE = 'registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim:v1.0'


def tracking_metrics(trajectory, speed):
    yaw = sorted(row[3] for row in trajectory)
    cross = sorted(abs(row[2]) for row in trajectory)
    # Difference interpolated at t-0.2 s to measure the velocity over a gait subcycle.
    first = 0
    vx_errors = []
    for t, x, _, _ in trajectory:
        past = t - 200_000_000
        if past < trajectory[0][0]:
            continue
        while trajectory[first + 1][0] <= past:
            first += 1
        t0, x0, _, _ = trajectory[first]
        t1, x1, _, _ = trajectory[first+1]
        old_x = x0 + (x1 - x0) * (past - t0) / (t1 - t0)
        vx_errors.append(((x - old_x) / .2 - speed)**2)
    elapsed = (trajectory[-1][0] - trajectory[0][0]) / 1e9 if trajectory else 0.
    return {'p95_abs_lateral_m': round(cross[math.ceil(.95*len(cross))-1], 4) if cross else None,
            'p95_abs_heading_deg': round(yaw[math.ceil(.95*len(yaw))-1], 3) if yaw else None,
            'mean_forward_mps': round(trajectory[-1][1] / elapsed, 4) if elapsed > 0 else None,
            'vx_rmse_mps': round(math.sqrt(sum(vx_errors)/len(vx_errors)), 4) if vx_errors else None}


def pose_probe(speed):
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from unitree_go.msg import LowCmd

    rclpy.init()
    node = rclpy.create_node('t3_local_evaluator')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)
    command = Twist()
    command.linear.x = speed
    sim_ns = None
    sample_times = []
    start = heading = origin = finish = result = None
    pending_fall = ()
    peak_abs_lateral = 0.0
    trajectory = []
    violations_since = [None, None, None]
    wall_start = time.monotonic()
    clock_wall = odom_wall = None

    def send():
        if start is not None:
            pub.publish(command)

    def observe_clock(msg):
        nonlocal sim_ns, clock_wall
        now = msg.clock.sec * 1_000_000_000 + msg.clock.nanosec
        if sim_ns is None or now > sim_ns:
            clock_wall = time.monotonic()
        sim_ns = now

    def observe_lowcmd(_msg):
        if sim_ns is not None:
            sample_times.append(sim_ns)

    def observe_odom(msg):
        nonlocal start, heading, origin, finish, result, pending_fall, odom_wall
        nonlocal peak_abs_lateral
        ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        odom_wall = time.monotonic()
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        if start is None:
            if not sample_times or not pub.get_subscription_count():
                return
            start = ns
            yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
            heading = math.cos(yaw), math.sin(yaw)
            pub.publish(command)
        elapsed = (ns - start) / 1e9
        roll = math.atan2(2 * (q.w*q.x + q.y*q.z), 1 - 2 * (q.x*q.x + q.y*q.y))
        pitch = math.asin(max(-1, min(1, 2 * (q.w*q.y - q.z*q.x))))
        violations = p.z < 0.16, abs(roll) > math.radians(50), abs(pitch) > math.radians(50)
        for i, violates in enumerate(violations):
            if not violates:
                violations_since[i] = None
            elif violations_since[i] is None:
                violations_since[i] = ns
        if finish is not None:
            pending_fall = tuple(i for i in pending_fall if violations_since[i] is not None)
        observed = pending_fall if finish is not None else range(len(violations_since))
        fallen = any(violations_since[i] is not None and ns - violations_since[i] > 500_000_000
                     for i in observed)
        if origin is None and elapsed >= 1.5:
            origin = p.x, p.y
        dx, dy = (p.x - origin[0], p.y - origin[1]) if origin is not None else (0.0, 0.0)
        forward = dx * heading[0] + dy * heading[1]
        lateral = -dx * heading[1] + dy * heading[0]
        if origin is not None and finish is None and elapsed <= 91.5:
            yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
            heading_error = math.atan2(math.sin(yaw)*heading[0] - math.cos(yaw)*heading[1],
                                       math.cos(yaw)*heading[0] + math.sin(yaw)*heading[1])
            trajectory.append((ns, forward, lateral, abs(math.degrees(heading_error))))
            peak_abs_lateral = max(peak_abs_lateral, abs(lateral))
        if finish is None and forward >= 3.0 and elapsed <= 91.5:
            finish = elapsed, forward, lateral
            pending_fall = tuple(i for i, violates in enumerate(violations) if violates)
        reached = finish is not None and not pending_fall
        # Preserve the on-time crossing while a possible fall resolves.
        if fallen or reached or (finish is None and elapsed > 91.5):
            end_window = start + 5_000_000_000
            window = [s for s in sample_times if start <= s < end_window]
            gaps = [start, *window, end_window]
            if reached:
                elapsed, forward, lateral = finish
            result = {
                'success': reached and not fallen,
                'fallen': fallen,
                'forward_m': round(forward, 4),
                'lateral_m': round(lateral, 4),
                'peak_abs_lateral_m': round(peak_abs_lateral, 4),
                'scored_sim_s': round(max(0.0, elapsed - 1.5), 3),
                'lowcmd_hz_first_5s': round(len(window) / 5, 1) if elapsed >= 5 else None,
                'lowcmd_max_gap_ms_first_5s': round(max(b-a for a, b in zip(gaps, gaps[1:])) / 1e6, 2) if elapsed >= 5 else None,
                **tracking_metrics(trajectory, speed),
            }

    node.create_subscription(Clock, '/clock', observe_clock, qos_profile_sensor_data)
    node.create_subscription(Odometry, '/odom/ground_truth', observe_odom, qos_profile_sensor_data)
    node.create_subscription(LowCmd, '/lowcmd', observe_lowcmd, qos_profile_sensor_data)
    node.create_timer(0.05, send)
    try:
        while result is None:
            rclpy.spin_once(node, timeout_sec=0.2)
            wall_now = time.monotonic()
            if start is None and wall_now - wall_start > 15:
                if any(t is None or wall_now - t > 2 for t in (clock_wall, odom_wall)):
                    raise RuntimeError('Simulator is not publishing progressing /clock and odometry')
                result = {'success': False, 'error': 'participant_not_ready'}
            elif wall_now - wall_start > 120:
                raise RuntimeError('Local episode exceeded its wall-time limit')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    print(json.dumps(result))


def episode(launcher, participant, sim_image, speed):
    command = [sys.executable, '-u', str(launcher), '--task', 'T3', '--headless',
               '--sim-image', sim_image, '--participant-image', participant]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, start_new_session=True) as proc:
        transcript = []
        result = failure = None
        try:
            sim = part = None
            for line in proc.stdout:
                transcript.append(line)
                if line.startswith('Simulator='):
                    sim = line.partition('=')[2].strip()
                elif line.startswith('Participant='):
                    part = line.partition('=')[2].strip()
                elif line.startswith('Pair started') and sim and part:
                    break
            else:
                raise RuntimeError('Public launcher did not start both containers')
            probe = subprocess.run([
                'docker', 'exec', '-i', sim, 'bash', '-ec',
                'source /etc/go1_sim_env.sh; exec python3 - --probe "$1"', '_', str(speed),
            ], input=Path(__file__).read_text(), capture_output=True, text=True, timeout=125, check=True)
            result = json.loads(probe.stdout)
        except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            failure = exc
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            tail, _ = proc.communicate(timeout=40)
            transcript.append(tail)
        log = ''.join(transcript)
        if proc.returncode == 1 and part and f'LOCAL error: {part} exited unexpectedly (exit ' in log:
            print(log, file=sys.stderr, end='')
            return {'success': False, 'error': 'participant_exited'}
        if failure or proc.returncode != 130:
            print(log, file=sys.stderr, end='')
            if isinstance(failure, subprocess.CalledProcessError):
                print(failure.stderr, file=sys.stderr, end='')
            raise RuntimeError(f'Local episode infrastructure failed (launcher exit {proc.returncode})') from failure
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulator', required=True, type=Path, help='Path to go1-simulator-public')
    parser.add_argument('--participant', required=True, help='Integrated Participant image tag')
    parser.add_argument('--sim-image', default=SIM_IMAGE)
    parser.add_argument('--episodes', default=10, type=int)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    ping = json.loads(subprocess.check_output(['docker', 'run', '--rm', '--network', 'none',
                                               args.participant, 'ping'], text=True, timeout=10))
    speed = ping['preferred_speed_mps']
    if not 0.1 <= speed <= 0.6:
        parser.error('Participant declared a speed outside the T3 range')
    wins = 0
    for index in range(1, args.episodes + 1):
        result = episode(args.simulator / 'run_local.py', args.participant, args.sim_image, speed)
        wins += result['success']
        print(json.dumps({'episode': index, 'command_mps': speed, **result}), flush=True)
    print(json.dumps({'successful': wins, 'total': args.episodes}), flush=True)
    return 0 if wins * 10 >= args.episodes * 7 else 1


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--probe':
        pose_probe(float(sys.argv[2]))
    else:
        raise SystemExit(main())

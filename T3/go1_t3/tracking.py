"""Bounded command shaping from Go1 proprioception, independent of the actor."""

from dataclasses import dataclass
import math

import numpy as np


def yaw(quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


@dataclass(frozen=True)
class Profile:
    frequency: float = 3.0
    swing_m: float = 0.08
    speed_gain: float = 1.0
    yaw_gain: float = 0.0
    cross_gain: float = 0.0
    def __post_init__(self):
        for value, lo, hi in ((self.frequency, 2.4, 3.4), (self.swing_m, .06, .08),
                              (self.speed_gain, 1., 2.8), (self.yaw_gain, 0., 1.6),
                              (self.cross_gain, 0., 3.)):
            if type(value) not in (int, float) or not lo <= value <= hi:
                raise ValueError('Tracking profile is outside the tested parameter bounds')
        if self.cross_gain and not self.yaw_gain:
            raise ValueError('Cross-track correction requires heading feedback')


def configure_gait(walk, profile):
    walk.frequency = profile.frequency
    walk.commands[4] = profile.frequency
    walk.commands[9] = 0.15 * profile.swing_m

# Symmetry follows FR, FL, RR, RL and the public Go1 MJCF frames.
_SIDE = np.array([-1., 1., -1., 1.])
_FRONT = np.array([1., 1., -1., -1.])


def stance_velocity(q, dq, omega, load):
    """Body velocity from low-slip stance feet; None when no reliable support."""
    use = load >= 15
    if not use.any():
        return None
    hip, thigh, calf = q.reshape(4, 3).T[:, use]
    hip_v, thigh_v, calf_v = dq.reshape(4, 3).T[:, use]
    side = _SIDE[use]
    sh, ch = np.sin(hip), np.cos(hip)
    st, ct = np.sin(thigh), np.cos(thigh)
    sk, ck = np.sin(thigh + calf), np.cos(thigh + calf)
    # The collision sphere's center is 0.213 m past the calf axis.
    length = 0.213
    leg_z = -length * (ct + ck)
    leg_y = side * 0.08
    dz = length * (st * thigh_v + sk * (thigh_v + calf_v))
    pos = np.column_stack((0.1881 * _FRONT[use] - length * (st + sk),
                           0.04675 * side + ch*leg_y - sh*leg_z, sh*leg_y + ch*leg_z))
    vel = np.column_stack((-length * (ct*thigh_v + ck*(thigh_v + calf_v)),
                           -(sh*leg_y + ch*leg_z)*hip_v - sh*dz,
                           (ch*leg_y - sh*leg_z)*hip_v + ch*dz))
    estimates = -vel - np.cross(omega, pos)
    # Reject inconsistent/support-switch samples rather than integrating a spike.
    median = np.median(estimates, axis=0)
    good = np.linalg.norm(estimates - median, axis=1) < 0.35
    if not good.any():
        return None
    return np.average(estimates[good], axis=0, weights=load[use][good])


class CommandTracker:
    def __init__(self, profile):
        self.profile = profile
        self.reset()

    def reset(self):
        self.heading = None
        self.cross_track = 0.0
        self.lateral_v = 0.0

    def step(self, command, q, dq, quaternion, gyro, loads, dt):
        vx, vy, wz = command
        p = self.profile
        if vx <= 0 or abs(vy) > 1e-6 or abs(wz) > 1e-6:
            self.reset()
            return command
        vx = min(p.speed_gain * vx, 1.5)
        if not p.yaw_gain:
            return vx, vy, wz
        w, x, y, z = quaternion / np.linalg.norm(quaternion)
        phase = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        if self.heading is None:
            self.heading = phase
        error = wrap(phase - self.heading)
        v = stance_velocity(q, dq, gyro, loads) if p.cross_gain and np.isfinite(gyro).all() else None
        desired_offset = 0.
        if v is not None:
            # Project body velocity onto the axis perpendicular to the initial heading.
            c, s = math.cos(self.heading), math.sin(self.heading)
            side_v = (2*c*(w*z + x*y) - s*(1 - 2*(y*y + z*z)))*v[0] \
                + (c*(1 - 2*(x*x + z*z)) - 2*s*(x*y - w*z))*v[1] \
                + (2*c*(y*z - w*x) - 2*s*(x*z + w*y))*v[2]
            self.lateral_v += min(1., dt / .16) * (side_v - self.lateral_v)
            self.cross_track = min(.55, max(-.55, self.cross_track + dt * (self.lateral_v - self.cross_track / 18)))
            desired_offset = -math.atan(p.cross_gain * self.cross_track)
        else:
            self.lateral_v *= max(0., 1 - dt / .16)
            self.cross_track *= max(0., 1 - dt / 18)
        wz = min(.4, max(-.4, p.yaw_gain * wrap(desired_offset - error)))
        return vx, 0.0, wz

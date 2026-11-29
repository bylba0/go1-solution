"""Fast T3 rollouts on the public Go1 MJCF, without ROS transport."""

from dataclasses import dataclass
import math

import mujoco as mj
import numpy as np
import torch

from go1_t3.policy import KD, KP, PERIOD_NS, WalkPolicy
from go1_t3.safety import CollisionCheck, SafetyFilter

TORQUE_LIMIT = np.array([23.7, 23.7, 35.55] * 4)
DEG_50_COS = math.cos(math.radians(50))
FALL_SIN_PITCH = math.sin(math.radians(50))
SCORED_START = 1.5


@dataclass(frozen=True)
class Scenario:
    seed: int
    speed: float
    contact_friction_scale: float
    hold_s: float
    clock_steps: tuple[int, ...]
    actuator_lag: int
    sensor_lag: int
    joint_noise: float
    startup_yaw: float


def make_scenarios(seeds, nominal=False):
    for seed in seeds:
        rng = np.random.default_rng(seed)
        clock_steps = rng.choice([5, 6, 11], size=256, p=[0.797, 0.20, 0.003])
        yield Scenario(
            seed, 0.5 if nominal else float(rng.uniform(0.47, 0.53)),
            1.0 if nominal else float(rng.uniform(0.85, 1.15)),
            float(rng.uniform(0.4, 1.8)),
            tuple(int(step) for step in clock_steps), int(rng.integers(1, 3)),
            int(rng.integers(0, 3)), 0.0 if nominal else 0.013,
            0.0 if nominal else float(rng.uniform(-math.pi, math.pi)),
        )


class Rollout:
    def __init__(self, model_dir, weights_dir, exported=None, *, modules=None):
        self.collision = CollisionCheck(model_dir)
        self.model = self.collision.model
        self.data = mj.MjData(self.model)
        self.home = self.model.key('home').id
        self.qpos = slice(7, 19)
        self.qvel = slice(6, 18)
        if self.collision.qadr != list(range(7, 19)):
            raise ValueError('Public MuJoCo model did not use the expected joint ordering')
        # Go1MuJoCo disables the position actuators and applies clipped PD torques.
        self.model.actuator_gainprm[:, 0] = 0.0
        self.model.actuator_biasprm[:, :] = 0.0
        # Foot spheres have priority over the floor for this model's contacts.
        self.contact_geoms = [self.model.geom(name).id for name in ('floor', 'FR', 'FL', 'RR', 'RL')]
        self.friction = self.model.geom_friction[self.contact_geoms].copy()
        self.dt = self.model.opt.timestep
        self.walk = WalkPolicy(weights_dir, modules=modules)
        self.bias = dict(self.walk.body.named_parameters())['6.bias']
        self.base_bias = self.bias.detach().numpy().copy()
        self.original = self.walk.body
        self.exported = torch.jit.load(str(exported), map_location='cpu').eval() if exported else None

    def evaluate(self, bias, scenario, seconds, finish_m=None, use_exported=False):
        self.walk.body = self.exported if use_exported else self.original
        if not use_exported:
            with torch.no_grad():
                self.bias.copy_(torch.as_tensor(self.base_bias if bias is None else bias, dtype=torch.float32))
        self.walk.history.fill(0)
        self.walk.actions.fill(0)
        self.walk.clocks.fill(0)
        self.walk.phase = 0.0
        m, d, dt = self.model, self.data, self.dt
        mj.mj_resetDataKeyframe(m, d, self.home)
        self.model.geom_friction[self.contact_geoms] = self.friction * scenario.contact_friction_scale
        d.qpos[3] = math.cos(scenario.startup_yaw / 2)
        d.qpos[6] = math.sin(scenario.startup_yaw / 2)
        d.qpos[self.qpos] += np.random.default_rng(scenario.seed + 5_001).normal(0, scenario.joint_noise, 12)
        mj.mj_forward(m, d)
        safety = SafetyFilter(self.collision)
        safety.initialize(d.qpos[self.qpos])
        q, dq, actuator = d.qpos[self.qpos], d.qvel[self.qvel], d.qfrc_applied[self.qvel]
        desired = np.tile([0., 0., KP, KD, 0.], (12, 1))
        speed = np.array([scenario.speed, 0., 0.], dtype=np.float32)
        target, gains = safety.q, (40., 2.)
        begin = round(scenario.hold_s / dt)
        warm = begin + round(SCORED_START / dt)
        limit = warm + round(seconds / dt)
        clock_idx, next_clock, pending_at = 0, 0, -1
        last_policy = -100
        nominal_steps = math.ceil((PERIOD_NS / 1e9 - 0.001) / dt)
        sensor = np.empty((scenario.sensor_lag + 1, 28), dtype=np.float32)
        quat = d.qpos[3:7]
        # Express reward in the initial body heading; these values are never observations.
        c, s = 1., 0.
        progress = lateral = peak = integrated = 0.
        violations = [0, 0, 0]
        fallen = False
        origin_x = origin_y = 0.
        crossing = None
        pending_fall = ()
        for i in range(limit + round(0.5 / dt) + 2):
            slot = sensor[i % len(sensor)]
            slot[:12], slot[12:24], slot[24:] = q, dq, quat
            if i == begin:
                w, x, y, z = d.qpos[3:7]
                heading = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
                c, s = math.cos(heading), math.sin(heading)
            if i == warm:
                origin_x, origin_y = d.qpos[:2]
            if i == next_clock:
                now_ns = round(i * dt * 1e9)
                pending_target, fields = safety.step(now_ns)
                pending_gains = (fields[0, 1], fields[0, 2])
                pending_at = i + scenario.actuator_lag
                if i >= begin and i - last_policy >= nominal_steps:
                    measured = sensor[(i - scenario.sensor_lag) % len(sensor)]
                    desired[:, 0] = self.walk.step(measured[:12], measured[12:24], measured[24:], speed)
                    safety.receive(desired, now_ns)
                    last_policy = i
                next_clock += scenario.clock_steps[clock_idx % len(scenario.clock_steps)]
                clock_idx += 1
            if i == pending_at:
                target, gains = pending_target, pending_gains
            if i >= begin:
                w, x, y, z = d.qpos[3:7]
                roll_bad = (1 - 2 * (x*x + y*y)) < DEG_50_COS * math.hypot(1 - 2 * (x*x + y*y), 2 * (w*x + y*z))
                bad = (d.qpos[2] < 0.16, roll_bad, abs(2 * (w*y - z*x)) > FALL_SIN_PITCH)
                for j, active in enumerate(bad):
                    violations[j] = violations[j] + 1 if active else 0
                if crossing is not None:
                    pending_fall = tuple(j for j in pending_fall if violations[j])
                tracked = pending_fall if crossing is not None else range(len(violations))
                fallen = any(violations[j] * dt > 0.5 for j in tracked)
            if warm <= i <= limit and crossing is None:
                dx, dy = d.qpos[0] - origin_x, d.qpos[1] - origin_y
                progress, lateral = c*dx + s*dy, -s*dx + c*dy
                peak = max(peak, abs(lateral))
                integrated += abs(lateral) * dt
                if finish_m is not None and progress >= finish_m:
                    crossing = i
                    pending_fall = tuple(j for j, frames in enumerate(violations) if frames)
            if fallen or (crossing is not None and not pending_fall) or (crossing is None and i == limit):
                break
            np.clip(gains[0] * (target - q) - gains[1] * dq, -TORQUE_LIMIT, TORQUE_LIMIT, out=actuator)
            mj.mj_step(m, d)
        finished = crossing is not None and not fallen and not pending_fall
        elapsed = max(dt, ((crossing if finished else min(i, limit)) - warm) * dt)
        return {'forward_m': float(progress), 'lateral_m': float(lateral),
                'peak_lateral_m': float(peak), 'mean_abs_lateral_m': float(integrated / elapsed),
                'seconds': elapsed, 'fallen': fallen, 'finished': finished}

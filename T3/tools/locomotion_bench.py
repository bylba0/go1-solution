"""Paired Go1 locomotion benchmark. Ground truth is used only for scoring and disturbances."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import statistics

import mujoco as mj
import numpy as np

from go1_t3.policy import KD, KP, PERIOD_NS
from go1_t3.safety import SafetyFilter, TIMEOUT_NS
from go1_t3.tracking import CommandTracker, Profile, configure_gait, wrap, yaw
from .fine_tune_env import Rollout, TORQUE_LIMIT, make_scenarios


@dataclass(frozen=True)
class Trial:
    seed: int
    name: str
    speed: float = 0.5
    distance: float = 8.0
    friction: float = 1.0
    payload_kg: float = 0.0
    push_ns: float = 0.0  # signed lateral impulse in N*s, applied over 0.2 s


def matrix(split):
    if split == 'screen':
        return [Trial(56120, 'nominal', distance=4),
                Trial(56121, 'slippery', distance=4, friction=0.68),
                Trial(56122, 'payload_push', distance=4, payload_kg=1.5, push_ns=3)]
    # Unseen starts, friction, payload, and both impulse directions. No selection on this set.
    groups = [('nominal', {}), ('low_speed', {'speed': .3, 'distance': 4}),
              ('slippery', {'friction': .60}), ('payload', {'payload_kg': 2.0}),
              ('push_left', {'push_ns': 4.0}), ('push_right', {'push_ns': -4.0})]
    return [Trial(74191 + i*10 + j, name, **settings)
            for i, (name, settings) in enumerate(groups) for j in range(3)]


def designs(split, profile_path):
    results = [('upstream', False, Profile()), ('cem', True, Profile())]
    if split == 'screen':
        results += [('gait_a', True, Profile(2.4, .08)), ('gait_b', True, Profile(3.4, .06)),
                    ('yaw', True, Profile(yaw_gain=1.6)),
                    ('stance', True, Profile(yaw_gain=1.6, cross_gain=3.0))]
        for gain in (1.6, 2.2, 2.8):
            for mode, cross in [('yaw', 0.), ('stance', 3.0)]:
                for freq in (2.7, 3.0, 3.4):
                    p = Profile(freq, .08, gain, 1.6, cross)
                    results.append((f'{mode}_{gain:g}_{freq:g}', True, p))
    else:
        results.append(('candidate', True, Profile(**json.loads(profile_path.read_text()))))
    return results


_ENV = None


def init_worker(model, weights, checkpoint):
    global _ENV
    _ENV = Rollout(model, weights, checkpoint)


def simulate(job):
    return _simulate(job)


def _simulate(job, duration_s=90.):
    name, tuned, profile, trial = job
    e = _ENV
    m, d, dt = e.model, e.data, e.dt
    scenario, = make_scenarios([trial.seed])
    scenario = replace(scenario, speed=trial.speed, contact_friction_scale=trial.friction)
    walk = e.walk
    walk.body = e.exported if tuned else e.original
    configure_gait(walk, profile)
    walk.history.fill(0)
    walk.actions.fill(0)
    walk.clocks.fill(0)
    walk.phase = 0.0
    tracker = CommandTracker(profile)
    calf_index = {m.body(f'{leg}_calf').id: i for i, leg in enumerate(('FR', 'FL', 'RR', 'RL'))}
    support_geoms = {i: calf_index[body] for i, body in enumerate(m.geom_bodyid) if body in calf_index}
    trunk = m.body('trunk').id
    old_mass, old_inertia = m.body_mass[trunk], m.body_inertia[trunk].copy()
    try:
        if trial.payload_kg:
            m.body_mass[trunk] = old_mass + trial.payload_kg
            m.body_inertia[trunk] = old_inertia * m.body_mass[trunk] / old_mass
            mj.mj_setConst(m, d)
        m.geom_friction[e.contact_geoms] = e.friction * trial.friction
        mj.mj_resetDataKeyframe(m, d, e.home)
        quat = d.qpos[3:7]
        quat[:] = math.cos(scenario.startup_yaw/2), 0, 0, math.sin(scenario.startup_yaw/2)
        q, dq = d.qpos[e.qpos], d.qvel[e.qvel]
        q += np.random.default_rng(trial.seed + 5001).normal(0, scenario.joint_noise, 12)
        d.xfrc_applied.fill(0)
        mj.mj_forward(m, d)
        safety = SafetyFilter(e.collision)
        safety.initialize(q)
        target, fields = safety.q, (0., 40., 2., 0.)
        dof_forces = d.qfrc_applied[e.qvel]
        desired = np.tile([0., 0., KP, KD, 0.], (12, 1))
        command = (trial.speed, 0., 0.)
        stance_load = np.zeros(4, dtype=np.int32)
        force = np.zeros(6)
        begin = round(scenario.hold_s / dt)
        warm = begin + round(1.5 / dt)
        push_start = warm + round(7.5 / dt)
        push_end = push_start + round(.2 / dt)
        deadline = warm + round(duration_s / dt)
        min_policy_steps = math.ceil((PERIOD_NS / 1e9 - .001) / dt)
        first_bad = [-1, -1, -1]
        last_policy, next_clock, arrive, clock_idx = -100, 0, -1, 0
        heading, c, s = 0., 1., 0.
        origin = (0., 0.)
        rejected = checked = invalid = commands = 0
        work = 0.
        trace = []
        fallen = False
        crossing = None
        end_tick = None
        pending = ()
        sampled = np.zeros((scenario.sensor_lag + 1, 35), dtype=np.float32)
        for i in range(deadline + round(.5 / dt) + 2):
            slot = sampled[i % len(sampled)]
            slot[:12], slot[12:24], slot[24:28], slot[28:31] = q, dq, quat, d.qvel[3:6]
            if profile.cross_gain and i + scenario.sensor_lag == next_clock:
                stance_load.fill(0)
                for index, contact in enumerate(d.contact):
                    for g, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                        if g in support_geoms and m.geom_bodyid[other] == 0:
                            mj.mj_contactForce(m, d, index, force)
                            stance_load[support_geoms[g]] += int(abs(force[0]))
                slot[31:] = stance_load
            if i == begin:
                heading = yaw(quat)
                c, s = math.cos(heading), math.sin(heading)
            if i == warm:
                origin = tuple(d.qpos[:2])
            if i == next_clock:
                ns = round(i * dt * 1e9)
                had_target = safety.target is not None and ns - safety.last_input_ns < TIMEOUT_NS
                queued, wire = safety.step(ns)
                queued_fields = tuple(wire[0])
                rejected += had_target and safety.target is None
                checked += had_target
                arrive = i + scenario.actuator_lag
                if i >= begin and i - last_policy >= min_policy_steps:
                    measured = sampled[(i - scenario.sensor_lag) % len(sampled)]
                    elapsed_policy = PERIOD_NS / 1e9 if last_policy < 0 else min(.1, (i - last_policy)*dt)
                    shaped = tracker.step(command, measured[:12], measured[12:24], measured[24:28],
                                          measured[28:31], measured[31:], elapsed_policy)
                    desired[:, 0] = walk.step(measured[:12], measured[12:24], measured[24:28], np.asarray(shaped))
                    safety.receive(desired, ns)
                    commands += 1
                    invalid += safety.target is None
                    last_policy = i
                next_clock += scenario.clock_steps[clock_idx % len(scenario.clock_steps)]
                clock_idx += 1
            if i == arrive:
                target, fields = queued, queued_fields
            if i >= begin:
                w, x, y, z = quat
                roll = math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
                pitch_sin = 2*(w*y-z*x)
                for j, bad in enumerate((d.qpos[2] < .16, abs(roll) > math.radians(50), abs(pitch_sin) > math.sin(math.radians(50)))):
                    first_bad[j] = (first_bad[j] if first_bad[j] >= 0 else i) if bad else -1
                if end_tick is not None:
                    pending = tuple(j for j in pending if first_bad[j] >= 0)
                tests = pending if end_tick is not None else (0, 1, 2)
                fallen = any(first_bad[j] >= 0 and (i-first_bad[j])*dt > .5 for j in tests)
            if warm <= i <= deadline and end_tick is None:
                dx, dy = d.qpos[0] - origin[0], d.qpos[1] - origin[1]
                forward, lateral = c*dx + s*dy, -s*dx + c*dy
                if forward >= trial.distance:
                    crossing = i
                if crossing is not None or i == deadline:
                    end_tick = i
                    pending = tuple(j for j, start in enumerate(first_bad) if start >= 0)
                if (i-warm) % 5 == 0 or crossing is not None or fallen or i == deadline:
                    trace.append(((i-warm)*dt, forward, lateral, math.degrees(abs(wrap(yaw(quat)-heading)))))
            if fallen or (end_tick is not None and not pending):
                break
            dq_ref, kp, kd, tau = fields
            np.clip(tau + kp*(target-q) + kd*(dq_ref-dq), -TORQUE_LIMIT, TORQUE_LIMIT, out=dof_forces)
            if i >= warm and end_tick is None:
                work += float(np.maximum(dof_forces * dq, 0).sum())*dt
            if trial.push_ns and i in (push_start, push_end):
                lateral_force = trial.push_ns / ((push_end-push_start)*dt) if i == push_start else 0.
                d.xfrc_applied[trunk, :2] = -s*lateral_force, c*lateral_force
            mj.mj_step(m, d)
        return summarize(trace, name, trial, crossing is not None and not pending, fallen, work,
                         float(m.body_mass.sum()), rejected, checked, invalid, commands)
    finally:
        if trial.payload_kg:
            m.body_mass[trunk], m.body_inertia[trunk] = old_mass, old_inertia
            mj.mj_setConst(m, d)


def summarize(trace, name, trial, reached, fallen, work, mass, rejected, checked, invalid, commands):
    data = np.asarray(trace, dtype=float).reshape(-1, 4)
    t, x, y, heading = data.T
    if len(t) >= 21:
        dt = t[20:] - t[:-20]
        vx, vy = (x[20:]-x[:-20])/dt, (y[20:]-y[:-20])/dt
        vel_rmse = float(np.sqrt(np.mean((vx-trial.speed)**2)))
        lateral_rmse = float(np.sqrt(np.mean(vy**2)))
        recovery = recovery_seconds(t[20:], vx, vy) if trial.push_ns else None
    else:
        vel_rmse = lateral_rmse = recovery = None
    seconds = float(t[-1]) if len(t) else 0.
    forward = float(x[-1]) if len(t) else 0.
    return {'controller': name, 'trial': asdict(trial), 'success': bool(reached and not fallen),
            'fallen': bool(fallen), 'seconds': seconds, 'forward_m': forward,
            'mean_forward_mps': forward/seconds if seconds else None,
            'finish_abs_cross_m': float(abs(y[-1])) if len(y) else None,
            'peak_cross_m': float(np.max(abs(y))) if len(y) else None,
            'p95_cross_m': float(np.quantile(abs(y), .95)) if len(y) else None,
            'p95_heading_deg': float(np.quantile(heading, .95)) if len(heading) else None,
            'vx_rmse_mps': vel_rmse, 'vy_rmse_mps': lateral_rmse,
            'recovery_s': recovery, 'cot_positive': work/(mass*9.81*forward) if forward > .1 else None,
            'collision_cancellations': rejected, 'active_safety_ticks': checked,
            'invalid_policy_commands': invalid, 'policy_commands': commands,
            'push_status': ('recovered' if recovery is not None else
                            'not_recovered' if trial.push_ns and seconds >= 8.4 else
                            'insufficient_followup' if trial.push_ns and seconds > 7.5 else
                            'not_observed' if trial.push_ns else 'not_requested')}


def recovery_seconds(time, vx, vy):
    before = (time >= 6.5) & (time < 7.5)
    if not before.any():
        return None
    forwards, lateral = np.median(vx[before]), np.median(vy[before])
    start = None
    for t, valid in zip(time, (abs(vx-forwards) <= .10) & (abs(vy-lateral) <= .08), strict=True):
        if t < 7.9:  # The 200 ms velocity window must begin after the impulse ends.
            continue
        start = (t if start is None else start) if valid else None
        if start is not None and t-start >= .5:
            return float(start-7.7)
    return None


def rank(rows):
    return (sum(r['fallen'] or not r['success'] for r in rows),
            statistics.mean(r['vx_rmse_mps'] + .65*r['p95_cross_m'] + .025*r['cot_positive']
                            if r['vx_rmse_mps'] is not None and r['cot_positive'] is not None else 5. for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--checkpoint', default=Path('checkpoints/body_fine_tuned.jit'), type=Path)
    p.add_argument('--profile', type=Path, help='Screen output (holdout input)')
    p.add_argument('--split', choices=('screen', 'holdout'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    if args.profile is None:
        p.error('--profile is required')
    if args.out.resolve() == args.profile.resolve() or (args.split == 'screen' and args.profile.exists()):
        p.error('Use distinct output and profile paths; screen may not replace an existing profile')
    body_digests = {}
    for tuned, path in ((False, args.weights / 'body_latest.jit'), (True, args.checkpoint)):
        with path.open('rb') as file:
            body_digests[tuned] = hashlib.file_digest(file, 'sha256').hexdigest()
    with (args.weights / 'adaptation_module_latest.jit').open('rb') as file:
        adaptation_digest = hashlib.file_digest(file, 'sha256').hexdigest()
    trials = matrix(args.split)
    variants = designs(args.split, args.profile)
    score = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=init_worker,
                             initargs=(args.model, args.weights, args.checkpoint)) as pool, args.out.open('x') as log:
        dispatched = pool.map(simulate, ((name, tuned, profile, trial) for name, tuned, profile in variants for trial in trials))
        for name, tuned, profile in variants:
            rows = [next(dispatched) for _ in trials]
            for row in rows:
                record = {**row, 'profile': asdict(profile), 'body_sha256': body_digests[tuned],
                          'adaptation_sha256': adaptation_digest}
                log.write(json.dumps(record) + '\n')
            log.flush()
            run = rank(rows)
            print(json.dumps({'controller': name, 'rank': run, 'profile': asdict(profile)}), flush=True)
            score.append((run, name, profile))
    if args.split == 'screen':
        order = sorted(r for r in score if r[1] not in ('upstream', 'cem'))
        selected, name, profile = order[0]
        with args.profile.open('x') as profile_file:
            json.dump(asdict(profile), profile_file, indent=2)
            profile_file.write('\n')
        print(json.dumps({'selected': name, 'rank': selected, 'profile': asdict(profile)}), flush=True)


if __name__ == '__main__':
    main()

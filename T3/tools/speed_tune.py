"""Search a small phase-conditioned residual on the CEM actor in public Go1 MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import hashlib
import io
import math
import multiprocessing as mp
from pathlib import Path
import statistics as st

import mujoco
import numpy as np
import torch

from go1_t3.policy import PERIOD_NS
from go1_t3.tracking import Profile
from . import locomotion_bench as bench
from .fine_tune import save_json, sha256


DIM = 30
HORIZON = 7.
# Conservative limits relative to the previous tracking profile on fixed-length paths.
CROSS_P95, CROSS_PEAK = .05, .08
TRAIN_TRIALS = (bench.Trial(90211, 'train_flat', distance=20.),
                bench.Trial(90233, 'train_grip', distance=20., friction=.86),
                bench.Trial(90262, 'train_payload', distance=20., payload_kg=.75))
SELECT_TRIALS = (bench.Trial(92691, 'select_flat'),
                 bench.Trial(92711, 'select_grip', friction=.83),
                 bench.Trial(92731, 'select_payload', payload_kg=1.))
ROBUST_TRAIN = (bench.Trial(98011, 'train_flat', distance=20.),
                bench.Trial(98031, 'train_grip', distance=20., friction=.60),
                bench.Trial(98061, 'train_payload', distance=20., payload_kg=2.),
                bench.Trial(98091, 'train_push', distance=20., push_ns=-4.))
ROBUST_SELECT = (bench.Trial(98601, 'select_flat'),
                 bench.Trial(98621, 'select_grip', friction=.60),
                 bench.Trial(98641, 'select_payload', payload_kg=2.),
                 bench.Trial(98661, 'select_push_left', push_ns=4.),
                 bench.Trial(98681, 'select_push_right', push_ns=-4.))


class SpeedActor(torch.nn.Module):
    """Original body plus bounded-search action gains and symmetric gait residuals."""

    def __init__(self, base, frequency):
        super().__init__()
        self.base = base
        self.register_buffer('head', torch.zeros(4, 12))
        # The previous clock is offset by one actor call, even when DDS skips ticks.
        delta = math.tau * frequency * PERIOD_NS / 1e9
        self.cos_delta, self.inv_sin_delta = math.cos(delta), 1. / math.sin(delta)
        self.register_buffer('leg_clocks', torch.arange(4).repeat_interleave(3))

    def set_residual(self, candidate):
        rows = candidate[:24].reshape(4, 2, 3).repeat(2, axis=1)
        # Actor order is FL, FR, RL, RR. The two sides mirror hip abduction.
        right = np.array([1, -1, 1, -1])
        rows[1:, :, 0] *= right
        rows[0] *= .55
        rows[1] *= .75
        rows[2:] *= 1.15
        rows[1] += .25 * candidate[24:].reshape(2, 3).repeat(2, axis=0) * np.column_stack((np.ones(4), right, right))
        self.head.copy_(torch.from_numpy(rows.reshape(4, 12)))

    def forward(self, obs):
        clocks = obs[:, 2096:2100].index_select(1, self.leg_clocks)
        previous = obs[:, 2026:2030].index_select(1, self.leg_clocks)
        quadrature = (clocks * self.cos_delta - previous) * self.inv_sin_delta
        return self.base(obs) * (1 + self.head[0]) + self.head[1] + self.head[2]*clocks + self.head[3]*quadrature


def load_verified(path, digest):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f'Input changed after verification: {path}')
    return torch.jit.load(io.BytesIO(contents), map_location='cpu').eval()


def pinned_environment(model, weights, checkpoint, digests):
    adaptation = load_verified(weights / 'adaptation_module_latest.jit', digests[1])
    body = load_verified(checkpoint, digests[0])
    env = bench.Rollout(model, weights, modules=(adaptation, body))
    bench._ENV = env
    if env.dt != .002:
        raise ValueError('Speed experiments require the public model timestep of 2 ms')
    return env, body


def init_training(model, weights, checkpoint, frequency, digests):
    env, base = pinned_environment(model, weights, checkpoint, digests)
    env.exported = SpeedActor(base, frequency).eval()


def train_episode(job):
    candidate, profile, trial, horizon = job
    bench._ENV.exported.set_residual(candidate)
    return bench._simulate(('training', True, profile, trial), horizon)


def loss(rows, delta, horizon):
    costs = []
    for row in rows:
        if row['fallen'] or abs(row['seconds'] - horizon) > .003 or row['invalid_policy_commands']:
            costs.append(10. + (horizon - row['seconds']))
            continue
        cross, p95 = row['peak_cross_m'], row['p95_cross_m']
        costs.append(row['vx_rmse_mps'] + .6*abs(row['mean_forward_mps'] - row['trial']['speed'])
                     + .5*row['vy_rmse_mps'] + .4*p95
                     + 3.*max(0., cross-CROSS_PEAK) + 3.*max(0., p95-CROSS_P95)
                     + .3*row['collision_cancellations']/max(1, row['active_safety_ticks']))
    return .8*st.mean(costs) + .2*max(costs) + .008*float(np.mean(delta**2))


def selection_rank(rows):
    failures = sum(not r['success'] or bool(r['invalid_policy_commands']) for r in rows)
    excess = [max(0., (r['peak_cross_m'] or 0.) - CROSS_PEAK)
              + max(0., (r['p95_cross_m'] or 0.) - CROSS_P95) for r in rows]
    nominal = rows[0]
    vx = 0. if nominal['mean_forward_mps'] is None else nominal['mean_forward_mps']
    nominal_rmse = 1. if nominal['vx_rmse_mps'] is None else nominal['vx_rmse_mps']
    nominal_gap = max(0., .45-vx, vx-.55) + max(0., nominal_rmse-.10)
    velocity_error = st.mean(r['vx_rmse_mps'] if r['vx_rmse_mps'] is not None else 1. for r in rows)
    return failures, sum(e > 0 for e in excess), max(excess), nominal_gap, velocity_error


def export(args, profile, candidate, record, base_digest):
    base = load_verified(args.checkpoint, base_digest)
    actor = SpeedActor(base, profile.frequency).eval()
    actor.set_residual(candidate)
    example = torch.zeros(1, next(base.parameters()).shape[1])
    with torch.no_grad():
        exported = torch.jit.trace(actor, example)
        temp = args.out / 'body-speed.tmp'
        exported.save(str(temp))
    artifact = args.out / 'body_speed.jit'
    temp.replace(artifact)
    manifest = args.out / 'selected.tmp'
    save_json(manifest, {**record, 'format': 2, 'parameters': candidate.tolist(),
                         'artifact': artifact.name, 'body_sha256': sha256(artifact)})
    manifest.replace(args.out / 'selected.json')


def train(args, profile):
    torch.set_num_threads(1)
    probes = ROBUST_TRAIN if args.robust else TRAIN_TRIALS[:args.conditions]
    horizon = 11. if args.robust else HORIZON
    args.out.mkdir(parents=True, exist_ok=False)
    initial = np.zeros(DIM, dtype=np.float32)
    if args.initial:
        previous = json.loads(args.initial.read_text())
        initial = np.array(previous['parameters'], dtype=np.float32)
        if initial.shape != (DIM,) or not np.isfinite(initial).all() or (abs(initial) > 1.6).any():
            raise ValueError('Invalid initial speed parameters')
        if 'format' not in previous:
            # V1 used mirrored instead of common-mode hip offsets in the final block.
            initial[[6, 9]] += initial[[24, 27]]/3
            initial[[24, 27]] = 0.
        if (abs(initial) > 1.6).any():
            raise ValueError('Migrated parameters exceed current search bounds')
    digests = (sha256(args.checkpoint), sha256(args.weights / 'adaptation_module_latest.jit'))
    src = Path(__file__).resolve().parent.parent
    save_json(args.out / 'config.json', {
        'algorithm': 'CEM on multiplicative action gains, offsets and sinusoidal joint residual',
        'checkpoint_sha256': digests[0], 'profile': asdict(profile),
        'adaptation_sha256': digests[1],
        'model_sha256': {name: sha256(args.model / name) for name in ('scene.xml', 'go1.xml', 't2_collision_pairs.csv')},
        'source_sha256': {name: sha256(src / name) for name in ('tools/speed_tune.py', 'tools/locomotion_bench.py',
                          'tools/fine_tune_env.py', 'go1_t3/policy.py', 'go1_t3/safety.py', 'go1_t3/tracking.py')},
        'seed': args.seed, 'population': args.population, 'generations': args.generations,
        'horizon_s': horizon, 'std': args.std, 'initial': initial.tolist(), 'trials': [asdict(t) for t in probes],
        'selection_trials': [asdict(t) for t in (ROBUST_SELECT if args.robust else SELECT_TRIALS)],
        'versions': {'mujoco': mujoco.__version__, 'torch': torch.__version__, 'numpy': np.__version__},
    })
    rng = np.random.default_rng(args.seed)
    mean = best = initial
    sigma = np.full(DIM, args.std)
    best_cost = math.inf
    with (ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=init_training,
                              initargs=(args.model, args.weights, args.checkpoint, profile.frequency, digests)) as pool,
          (args.out / 'training.jsonl').open('x') as log):
        for generation in range(args.generations+1):
            if generation:
                noise = rng.normal(size=(args.population//2, DIM)) * sigma
                batch = np.clip(np.vstack((best, mean, mean+noise, mean-noise)), -1.6, 1.6).astype(np.float32)
            else:
                factors = (0., .45, .60, .72, .82, .92, 1.) if args.robust and args.initial else (0., 1.)
                batch = np.array([factor*initial for factor in factors], dtype=np.float32) if args.initial else initial[None]
            n = len(probes)
            runs = list(pool.map(train_episode, ((p, profile, trial, horizon) for p in batch for trial in probes)))
            episodes = [runs[i:i+n] for i in range(0, len(runs), n)]
            costs = [loss(rows, p, horizon) for p, rows in zip(batch, episodes, strict=True)]
            order = np.argsort(costs, kind='stable')
            for i, (p, rows, cost) in enumerate(zip(batch, episodes, costs, strict=True)):
                log.write(json.dumps({'generation': generation, 'candidate': i, 'cost': cost,
                                      'parameters': p.tolist(), 'episodes': rows})+'\n')
            log.flush()
            index = order[0]
            if costs[index] < best_cost:
                best, best_cost, best_rows = batch[index].copy(), costs[index], episodes[index]
                if not generation and args.robust:
                    mean = best
            if generation:
                elite = batch[order[:max(4, len(batch)//5)]]
                mean = .22*mean + .78*elite.mean(axis=0)
                sigma = np.maximum(.055, .25*sigma + .75*elite.std(axis=0))
            print(json.dumps({'generation': generation, 'best_cost': best_cost,
                              'speed_mps': [r['mean_forward_mps'] for r in best_rows],
                              'peak_m': [r['peak_cross_m'] for r in best_rows]}), flush=True)


def select_actor(args, profile):
    config = json.loads((args.run / 'config.json').read_text())
    digests = check_inputs(args, profile, config)
    distinct = {}
    log_bytes = (args.run / 'training.jsonl').read_bytes()
    entries = [json.loads(line) for line in log_bytes.splitlines()]
    warm_count = sum(row['generation'] == 0 for row in entries)
    per_generation = 2 + 2*(config['population']//2)
    expected = [(g, i) for g in range(config['generations']+1)
                for i in range(warm_count if g == 0 else per_generation)]
    if warm_count not in (1, 2, 7) or [(r['generation'], r['candidate']) for r in entries] != expected:
        raise ValueError('Screening must complete before finalist selection')
    for row in entries:
        distinct.setdefault(tuple(row['parameters']), row)
    best = sorted(distinct.values(), key=lambda row: row['cost'])
    fast = best[:12]
    complete = (r for r in best[12:] if all(not ep['fallen'] and not ep['invalid_policy_commands']
                and abs(ep['seconds'] - config['horizon_s']) <= .003 for ep in r['episodes']))
    steady = sorted(complete, key=lambda r: max(ep['p95_cross_m'] + .5*ep['peak_cross_m']
                                                 for ep in r['episodes']))[:4]
    seeds = [distinct[k] for k in (tuple(config['initial']), (0.,)*DIM)]
    finalists = list({tuple(row['parameters']): row for row in (*fast, *steady, *seeds)}.values())
    args.out.mkdir(parents=True, exist_ok=False)
    config['screen_manifest_sha256'] = sha256(args.run / 'config.json')
    config['screen_log_sha256'] = hashlib.sha256(log_bytes).hexdigest()
    config['selection_source_sha256'] = sha256(Path(__file__))
    trials = [bench.Trial(**r) for r in config['selection_trials']]
    save_json(args.out / 'config.json', config)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=init_training,
                             initargs=(args.model, args.weights, args.checkpoint, profile.frequency, digests)) as pool:
        runs = list(pool.map(train_episode, ((np.array(row['parameters'], np.float32), profile, trial, 90.)
                                             for row in finalists for trial in trials)))
    count = len(trials)
    results = [{**row, 'selection_episodes': episodes, 'rank': selection_rank(episodes)}
               for i, row in enumerate(finalists) for episodes in [runs[i*count:(i+1)*count]]]
    save_json(args.out / 'finalists.json', results)
    top = min(range(len(results)), key=lambda i: results[i]['rank'])
    selected = results[top]
    torch.set_num_threads(1)
    export(args, profile, np.array(selected['parameters'], np.float32), selected, digests[0])
    print(json.dumps({'selected': top, 'rank': selected['rank'],
                     'speed_mps': [r['mean_forward_mps'] for r in selected['selection_episodes']]}), flush=True)


def init_validation(model, weights, baseline, actor, digests):
    env, base = pinned_environment(model, weights, baseline, digests)
    env.original = base
    env.exported = load_verified(actor, digests[2])


def check_inputs(args, profile, config):
    baseline = sha256(args.checkpoint)
    adaptation = sha256(args.weights / 'adaptation_module_latest.jit')
    if (baseline != config['checkpoint_sha256'] or adaptation != config['adaptation_sha256']
            or asdict(profile) != config['profile']):
        raise ValueError('Weights and profile differ from training inputs')
    model = {name: sha256(args.model / name) for name in config['model_sha256']}
    if model != config['model_sha256']:
        raise ValueError('Model differs from training inputs')
    return baseline, adaptation


def validate(args, profile):
    config = json.loads((args.run / 'config.json').read_text())
    selected = json.loads((args.run / 'selected.json').read_text())
    actor = args.run / selected['artifact']
    baseline, adaptation = check_inputs(args, profile, config)
    if sha256(actor) != selected['body_sha256']:
        raise ValueError('Actor differs from selected artifact')
    groups = [('flat', {}), ('grip', {'friction': .60}), ('payload', {'payload_kg': 2.}),
              ('push_left', {'push_ns': 4.}), ('push_right', {'push_ns': -4.})]
    seeds = {t['seed'] for key in ('selection_trials', 'trials') for t in config[key]}
    trials = [bench.Trial(args.seed+10*i+j, name, **opts) for i, (name, opts) in enumerate(groups) for j in range(3)]
    if any(t.seed in seeds for t in trials):
        raise ValueError('Holdout overlaps training or selection starts')
    jobs = [(name, is_tuned, profile, trial) for name, is_tuned in (('tracking', False), ('speed', True)) for trial in trials]
    digests = {'tracking': baseline, 'speed': selected['body_sha256']}
    with (ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=init_validation,
                              initargs=(args.model, args.weights, args.checkpoint, actor,
                                        (baseline, adaptation, digests['speed']))) as pool,
          args.out.open('x') as log):
        for row in pool.map(bench.simulate, jobs):
            row.update(body_sha256=digests[row['controller']], adaptation_sha256=adaptation, profile=asdict(profile))
            log.write(json.dumps(row)+'\n')
            log.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=Path('checkpoints/body_fine_tuned.jit'))
    p.add_argument('--profile', type=Path, default=Path('checkpoints/tracking_profile.json'))
    p.add_argument('--workers', type=int, default=16)
    sub = p.add_subparsers(dest='mode', required=True)
    fitting = sub.add_parser('train')
    fitting.add_argument('--out', type=Path, required=True)
    fitting.add_argument('--seed', type=int, default=91929)
    fitting.add_argument('--std', type=float, default=.48)
    fitting.add_argument('--population', type=int, default=28)
    fitting.add_argument('--generations', type=int, default=15)
    fitting.add_argument('--conditions', type=int, choices=(1, 2, 3), default=3)
    fitting.add_argument('--initial', type=Path)
    fitting.add_argument('--robust', action='store_true', help='Include nominal, low grip, +2 kg and a lateral push')
    selection = sub.add_parser('select')
    selection.add_argument('--run', type=Path, required=True)
    selection.add_argument('--out', type=Path, required=True)
    scoring = sub.add_parser('validate')
    scoring.add_argument('--out', type=Path, required=True)
    scoring.add_argument('--run', type=Path, required=True)
    scoring.add_argument('--seed', type=int, required=True, help='Prespecified seed for the independent comparison')
    args = p.parse_args()
    profile = Profile(**json.loads(args.profile.read_text()))
    if args.mode == 'train':
        if args.population < 8 or args.generations < 1 or not 0 < args.std <= 1.6:
            p.error('Training needs population >= 8, positive generations and std in (0, 1.6]')
        train(args, profile)
    elif args.mode == 'select':
        select_actor(args, profile)
    else:
        validate(args, profile)


if __name__ == '__main__':
    main()

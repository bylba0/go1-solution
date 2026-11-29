#!/usr/bin/env python3
"""Fine-tune Walk These Ways' last-layer biases using MuJoCo rollout rewards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from .fine_tune_env import Rollout, make_scenarios


_ROLLOUT = None


def init_worker(model, weights, exported):
    global _ROLLOUT
    _ROLLOUT = Rollout(model, weights, exported)


def simulate(job):
    return _ROLLOUT.evaluate(*job)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def input_digests(args):
    source = Path(__file__).resolve().parent.parent
    return {
        'base_body_sha256': sha256(args.weights / 'body_latest.jit'),
        'base_adaptation_sha256': sha256(args.weights / 'adaptation_module_latest.jit'),
        'model_sha256': {name: sha256(args.model / name) for name in ('go1.xml', 'scene.xml', 't2_collision_pairs.csv')},
        'source_sha256': {name: sha256(source / name) for name in (
            'tools/fine_tune.py', 'tools/fine_tune_env.py', 'go1_t3/policy.py', 'go1_t3/safety.py')},
    }


def simulate_all(executor, candidates, scenarios, seconds, finish_m=None):
    runs = list(executor.map(simulate, ((bias, scenario, seconds, finish_m, use_exported)
                                      for bias, use_exported in candidates for scenario in scenarios)))
    n = len(scenarios)
    return [runs[i:i+n] for i in range(0, len(runs), n)]


def reward(runs, baseline, delta):
    costs = []
    for run, reference in zip(runs, baseline, strict=True):
        x = run['forward_m']
        distance = reference['forward_m']
        # Penalize lateral error both at the endpoint and along the path; the
        # progress term rules out standing still or slowing down to score well.
        costs.append(abs(run['lateral_m']) + run['mean_abs_lateral_m']
                     + 0.4 * run['peak_lateral_m'] + 2.0 * max(0., 0.98 * distance - x)
                     + 6.0 * run['fallen'])
    return -(0.75 * np.mean(costs) + 0.25 * max(costs) + 0.4 * np.mean(delta**2))


def train(args, executor):
    # No holdout seeds here. Shared scenarios provide paired comparisons among candidates.
    scenarios = list(make_scenarios([21201, 21203], nominal=True)) + list(make_scenarios([21607, 21613]))
    rng = np.random.default_rng(args.seed)
    body_path = args.weights / 'body_latest.jit'
    base = dict(torch.jit.load(str(body_path), map_location='cpu').named_parameters())['6.bias'].detach().numpy().copy()
    inputs = input_digests(args)
    parent_digest = inputs['base_body_sha256']
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / 'config.json', {
        'algorithm': 'cross-entropy method / episodic policy search',
        'trainable': '6.bias', **inputs,
        'scenarios': [asdict(s) for s in scenarios], 'seed': args.seed,
        'population': args.population, 'generations': args.generations, 'scored_horizon_s': args.seconds,
        'workers': args.workers, 'max_abs_bias_delta': 0.28, 'initial_std': 0.08,
        'policy_rate_hz': 50, 'warmup_s': 1.5,
        'versions': {'mujoco': mujoco.__version__, 'torch': torch.__version__, 'numpy': np.__version__},
    })
    baseline, = simulate_all(executor, [(None, False)], scenarios, args.seconds)
    if any(r['fallen'] or r['forward_m'] <= 0 for r in baseline):
        raise RuntimeError('Base policy failed on at least one training scenario')
    bias_delta = np.zeros_like(base)
    best = (float(reward(baseline, baseline, bias_delta)), bias_delta.copy(), baseline)
    mu = bias_delta.copy()
    std = np.full_like(base, 0.08)
    save_json(args.out / 'baseline.json', {'reward': best[0], 'episodes': baseline})
    print(json.dumps({'stage': 'baseline', 'reward': best[0], 'episodes': baseline}), flush=True)
    wall_start = time.monotonic()
    with (args.out / 'training.jsonl').open('w') as log:
        for generation in range(1, args.generations + 1):
            noise = rng.normal(size=(args.population // 2, len(base))) * std
            deltas = np.clip(np.concatenate(([mu, best[1]], mu + noise, mu - noise), axis=0), -0.28, 0.28).astype(np.float32)
            evaluated = simulate_all(executor, ((base + delta, False) for delta in deltas), scenarios, args.seconds)
            scores = np.array([reward(rows, baseline, delta) for rows, delta in zip(evaluated, deltas, strict=True)])
            ranked = np.argsort(scores)[::-1]
            for index, (score, delta, rows) in enumerate(zip(scores, deltas, evaluated, strict=True)):
                log.write(json.dumps({'generation': generation, 'candidate': index, 'reward': float(score),
                                      'bias_delta': delta.tolist(), 'episodes': rows}) + '\n')
            log.flush()
            top = ranked[0]
            if scores[top] > best[0]:
                best = float(scores[top]), deltas[top].copy(), evaluated[top]
                save_json(args.out / 'actor_output_bias.json', {
                    'format': 1, 'parameter': '6.bias', 'base_body_sha256': parent_digest,
                    'bias': (base + best[1]).tolist(), 'generation': generation,
                    'objective': best[0], 'baseline_objective': float(reward(baseline, baseline, bias_delta)),
                })
            elite = deltas[ranked[:max(4, len(deltas) // 5)]]
            mu = 0.30 * mu + 0.70 * elite.mean(axis=0)
            std = np.maximum(0.015, 0.30 * std + 0.70 * elite.std(axis=0))
            print(json.dumps({'stage': 'generation', 'generation': generation, 'best_reward': best[0],
                              'mean_endpoint_drift_m': float(np.mean([abs(e['lateral_m']) for e in best[2]])),
                              'wall_s': round(time.monotonic() - wall_start, 2)}), flush=True)
    checkpoint = args.out / 'actor_output_bias.json'
    if not checkpoint.exists():
        raise RuntimeError('No trained candidate improved on the base network')
    body = torch.jit.load(str(body_path), map_location='cpu').eval()
    with torch.no_grad():
        dict(body.named_parameters())['6.bias'].copy_(torch.from_numpy(base + best[1]))
    torch.jit.save(body, str(args.out / 'body_fine_tuned.jit'))
    save_json(args.out / 'result.json', {'reward': best[0], 'episodes': best[2],
                'body_sha256': sha256(args.out / 'body_fine_tuned.jit')})


def validate(args, executor):
    run_dir = args.checkpoint.parent
    configuration = json.loads((run_dir / 'config.json').read_text())
    exported_digest = sha256(args.checkpoint)
    expected = json.loads((run_dir / 'result.json').read_text())['body_sha256']
    inputs = input_digests(args)
    if exported_digest != expected or any(configuration[key] != value for key, value in inputs.items()):
        raise RuntimeError('Export, upstream policy, code or model does not match the training records')
    scenarios = list(make_scenarios(range(31511, 31515), nominal=True)) + list(make_scenarios(range(43071, 43079)))
    original, trained = simulate_all(executor, [(None, False), (None, True)], scenarios, 90, finish_m=3.)
    comparisons = [{'scenario': asdict(s), 'baseline': a, 'fine_tuned': b}
                   for s, a, b in zip(scenarios, original, trained, strict=True)]
    for result in comparisons:
        print(json.dumps(result), flush=True)
    stats = []
    for batch in (original, trained):
        completed = [r for r in batch if r['finished']]
        stats.append({'finished': len(completed), 'fallen': sum(r['fallen'] for r in batch),
                      'median_abs_lateral_m': float(np.median([abs(r['lateral_m']) for r in completed])) if completed else None,
                      'median_peak_lateral_m': float(np.median([r['peak_lateral_m'] for r in completed])) if completed else None,
                      'median_seconds': float(np.median([r['seconds'] for r in completed])) if completed else None})
    report = {'baseline': stats[0], 'fine_tuned': stats[1], 'body_sha256': exported_digest,
              **inputs, 'episodes': comparisons}
    save_json(args.out, report)
    print(json.dumps({k: report[k] for k in ('baseline', 'fine_tuned')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--workers', type=int, default=12)
    modes = p.add_subparsers(dest='mode', required=True)
    learn = modes.add_parser('train')
    learn.add_argument('--out', required=True, type=Path)
    learn.add_argument('--seed', type=int, default=12314)
    learn.add_argument('--population', type=int, default=24, help='Even number of exploration candidates, excluding elite and mean')
    learn.add_argument('--generations', type=int, default=8)
    learn.add_argument('--seconds', type=float, default=12.)
    check = modes.add_parser('validate')
    check.add_argument('--out', required=True, type=Path)
    check.add_argument('--checkpoint', required=True, type=Path, help='Exported body_fine_tuned.jit from the training run')
    args = p.parse_args()
    if args.mode == 'train' and (args.population < 4 or args.population % 2 or args.generations < 1 or args.seconds <= 0):
        p.error('Training needs an even population >=4, at least one generation and a positive horizon')
    # Use spawn to avoid inheriting MuJoCo/PyTorch native thread state.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                             initializer=init_worker, initargs=(args.model, args.weights,
                                                                getattr(args, 'checkpoint', None))) as executor:
        (train if args.mode == 'train' else validate)(args, executor)


if __name__ == '__main__':
    main()

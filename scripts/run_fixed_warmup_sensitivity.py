"""Warm-up-length sensitivity study for Fixed VAE-MH."""

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from _bootstrap import add_project_root

add_project_root()

from src.experiment_runner import load_config, run_experiment


TARGETS = ("gaussian2d", "t2d", "gaussian10d", "gaussian20mode")
DEFAULT_WARMUPS = (5000, 10000, 20000)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--warmups", nargs="+", type=int, default=list(DEFAULT_WARMUPS))
    parser.add_argument("--production-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--output", type=Path, default=Path("Results") / "warmup_sensitivity")
    return parser.parse_args()


def configured_target(name, warmup, production_samples, seed):
    config = load_config(name)
    return replace(
        config,
        run=replace(
            config.run,
            seed=seed,
            nsamples=warmup + production_samples,
            warmup_samples=warmup,
            adaptation_interval=1000,
        ),
    )


def weighted_acceptance(diagnostics, key, attempts_key):
    production = [item for item in diagnostics if item.get("phase") == "production"]
    attempts = sum(item.get(attempts_key, 0) for item in production)
    if attempts == 0:
        return None
    accepted = sum(item.get(key, 0.0) * item.get(attempts_key, 0) for item in production)
    return float(accepted / attempts)


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main():
    args = parse_args()
    if args.production_samples < 1 or any(w < 1 for w in args.warmups):
        raise ValueError("warm-up and production sample counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []

    for target_idx, target in enumerate(args.targets):
        for warmup in args.warmups:
            seed = args.seed + target_idx
            config = configured_target(target, warmup, args.production_samples, seed)
            print(f"\n=== {target}: warm-up={warmup}, production={args.production_samples} ===", flush=True)
            start = time.perf_counter()
            result = run_experiment(config, algorithm="fixed_vae_mh", save=False)
            wall = time.perf_counter() - start
            metrics = result["metrics"]
            phase_times = result.get("phase_times", {})
            row = {
                "target": target,
                "seed": seed,
                "warmup_samples": warmup,
                "production_samples": args.production_samples,
                "proposal_updates": 1 + int(np.ceil(warmup / config.run.adaptation_interval)),
                "wall_time_seconds": wall,
                "warmup_seconds": phase_times.get("warmup_seconds"),
                "production_seconds": phase_times.get("production_seconds"),
                "mean_ess": metrics.get("mean_ess"),
                "min_ess": metrics.get("min_ess"),
                "mean_ess_per_wall_second": metrics.get("mean_ess", 0.0) / wall,
                "mode_coverage_nearest": metrics.get("mode_coverage_nearest"),
                "mode_coverage_within_radius": metrics.get("mode_coverage_within_radius"),
                "mode_tv_distance_nearest": metrics.get("mode_tv_distance_nearest"),
                "mode_tv_distance_within_radius": metrics.get("mode_tv_distance_within_radius"),
                "mode_transition_rate": metrics.get("mode_transition_rate"),
                "global_acceptance": weighted_acceptance(result["diagnostics"], "vae_acceptance", "vae_attempts"),
                "local_mh_acceptance": weighted_acceptance(result["diagnostics"], "mh_acceptance", "mh_attempts"),
            }
            rows.append(row)
            print(json.dumps(row, indent=2, default=json_default), flush=True)

    fields = list(rows[0])
    with open(args.output / "warmup_sensitivity.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(args.output / "warmup_sensitivity.json", "w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2, default=json_default)
    print(f"\nSaved {args.output / 'warmup_sensitivity.csv'}", flush=True)


if __name__ == "__main__":
    main()

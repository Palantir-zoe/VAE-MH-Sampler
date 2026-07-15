"""Run five repeated Student-2D comparison experiments.

This mirrors the finalized Gaussian-2D repeat workflow:
it runs RMH, Diffusion-MH, Adaptive VAE-MH, and Fixed VAE-MH for five seeds, saves the full chains,
and then launches postprocessing to recompute metrics and generate summary
figures from the stored chains.

Results are saved under:
    Results/t2d_repeats/exp_1th ... exp_5th
"""

import contextlib
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from _bootstrap import add_project_root

add_project_root()

from src.experiment_config import config_to_dict
from src.experiment_runner import load_config, run_experiment


OUT_ROOT = Path(os.environ.get("T2D_OUT_ROOT", str(Path("Results") / "t2d_repeats")))
BASE_SEED = int(os.environ.get("T2D_BASE_SEED", "1000"))
N_REPEATS = int(os.environ.get("T2D_N_REPEATS", "5"))

METHODS = (
    ("rmh", "RMH", "pure_mh", None),
    ("diffusion_mh", "Diffusion-MH", "diffusion_mh", None),
    ("adaptive_vae_mh", "Adaptive VAE-MH", "adaptive_vae_mh", "gmm"),
    ("fixed_vae_mh", "Fixed VAE-MH", "fixed_vae_mh", "gmm"),
)

def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=json_default)


def canonical_jsonable(data):
    return json.loads(json.dumps(data, default=json_default))


def config_matches_saved(exp_dir, exp_nth, method_key, config):
    config_path = exp_dir / method_key / f"{exp_nth}_{method_key}_config.json"
    if not config_path.exists():
        return False
    with open(config_path, encoding="utf-8") as f:
        saved = json.load(f)
    return saved == canonical_jsonable(config_to_dict(config))


def method_is_complete(exp_dir, exp_nth, method_key, config):
    method_dir = exp_dir / method_key
    required = (
        method_dir / f"{exp_nth}_{method_key}_full.npy",
        method_dir / f"{exp_nth}_{method_key}_diagnostics.json",
        method_dir / f"{exp_nth}_{method_key}_config.json",
        method_dir / f"{exp_nth}_{method_key}_timing.json",
    )
    return all(path.exists() for path in required) and config_matches_saved(exp_dir, exp_nth, method_key, config)


def log_path(method_dir, exp_nth, method_key):
    return method_dir / f"{exp_nth}_{method_key}.log"


def build_config(exp_seed, vae_model):
    config = load_config("t2d", vae_model=vae_model)
    return replace(config, run=replace(config.run, seed=exp_seed))


def run_method(exp_nth, exp_seed, method_key, method_label, algorithm, vae_model):
    exp_dir = OUT_ROOT / exp_nth
    method_dir = exp_dir / method_key
    method_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(exp_seed, vae_model)

    if method_is_complete(exp_dir, exp_nth, method_key, config):
        print(f"{exp_nth} | {method_label}: existing full chain found; skipping sampling.", flush=True)
        return

    print(f"{exp_nth} | {method_label}: sampling start", flush=True)
    start = time.perf_counter()
    with open(log_path(method_dir, exp_nth, method_key), "w", encoding="utf-8") as log_file:
        with contextlib.redirect_stdout(log_file):
            result = run_experiment(config, algorithm=algorithm, save=False)
    wall_time = time.perf_counter() - start

    np.save(method_dir / f"{exp_nth}_{method_key}_full.npy", result["samples"])
    save_json(result["diagnostics"], method_dir / f"{exp_nth}_{method_key}_diagnostics.json")
    save_json(config_to_dict(config), method_dir / f"{exp_nth}_{method_key}_config.json")
    save_json(
        {
            "exp_nth": exp_nth,
            "method": method_label,
            "algorithm": algorithm,
            "vae_model": vae_model or "",
            "seed": exp_seed,
            "wall_time_seconds": wall_time,
            "n_full_samples": int(result["samples"].shape[0]),
            "phase_times": result.get("phase_times", {}),
        },
        method_dir / f"{exp_nth}_{method_key}_timing.json",
    )
    print(f"{exp_nth} | {method_label}: wall={wall_time:.3f}s", flush=True)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    for exp_idx in range(1, N_REPEATS + 1):
        exp_nth = f"exp_{exp_idx}th"
        exp_seed = BASE_SEED + exp_idx
        print(f"\n===== {exp_nth} | seed={exp_seed} =====", flush=True)
        for method_key, method_label, algorithm, vae_model in METHODS:
            run_method(exp_nth, exp_seed, method_key, method_label, algorithm, vae_model)

    print("\nSampling stage complete. Running final postprocess...", flush=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name("postprocess_t2d_repeats.py"))], check=True)


if __name__ == "__main__":
    main()

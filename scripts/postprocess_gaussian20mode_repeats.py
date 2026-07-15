"""Finalize analysis and figures for Gaussian-20-mode repeated experiments.

This script does not sample. It reads the full chains produced by
`run_gaussian20mode_repeats.py`, applies the final trimming rule, recomputes all
metrics, and redraws the final PDF-only figures.

Final trimming rule:
    - RMH drops burn-in = 10000
    - Diffusion-MH and Adaptive VAE-MH drop 2000 initial training samples plus
      10000 burn-in states
    - Fixed VAE-MH drops its 10000 warm-up states; its initial training cloud
      is not prepended to the chain

Final figure style:
    - PDF only
    - order: RMH, Diffusion-MH, Adaptive VAE-MH, Fixed VAE-MH
    - white background, no title, no legend, no grid
    - axes labels: $x_1$, $x_2$
    - trace plots use saturated blue trajectories
    - sample plots use black points
    - corner plots match the other repeated-experiment postprocessors
    - a within-radius mode-occupancy comparison is included
    - ACF comparison uses the first coordinate of each trimmed chain
"""

import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pygtc import plotGTC

from _bootstrap import add_project_root

add_project_root()

from src.evaluate import ess_analysis
from src.experiment_runner import load_config, mode_metrics


ACF_MAX_LAG = 100
CORNER_MAX_SAMPLES = 25000
TRUE_SAMPLE_COUNT = 100000
OUT_ROOT = Path("Results") / "gaussian20mode_repeats"
BASE_SEED = 700
N_REPEATS = 5
METHODS = (
    ("rmh", "RMH", "pure_mh", ""),
    ("diffusion_mh", "Diffusion-MH", "diffusion_mh", ""),
    ("adaptive_vae_gmm_mh", "Adaptive VAE-MH", "adaptive_vae_mh", "gmm"),
    ("fixed_vae_gmm_mh", "Fixed VAE-MH", "fixed_vae_mh", "gmm"),
)

SUMMARY_FIELDS = (
    "exp_nth",
    "method",
    "algorithm",
    "vae_model",
    "seed",
    "initial_training_samples",
    "burnin",
    "warmup_samples",
    "trim_start",
    "n_full_samples",
    "n_post_burnin_samples",
    "wall_time_seconds",
    "sampler_time_seconds",
    "warmup_seconds",
    "production_seconds",
    "proposal_updates",
    "mean_ess",
    "min_ess",
    "max_ess",
    "mean_ess_per_wall_second",
    "mean_ess_per_sampler_second",
    "mode_coverage_nearest",
    "mode_coverage_within_radius",
    "mode_tv_distance_nearest",
    "mode_tv_distance_within_radius",
    "mode_transition_rate",
    "repeat_rate",
    "global_acceptance",
    "local_mh_acceptance",
    "samples_path",
    "full_samples_path",
    "metrics_path",
    "diagnostics_path",
    "trace_pdf_path",
    "sample_pdf_path",
    "corner_pdf_path",
    "combined_corner_pdf_path",
    "mode_occupancy_pdf_path",
    "acf_pdf_path",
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


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_rows_csv(path, rows, fieldnames=SUMMARY_FIELDS):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sampler_time(diagnostics):
    if not diagnostics:
        return None
    return float(diagnostics[-1].get("total_time", sum(item.get("iteration_time", 0.0) for item in diagnostics)))


def weighted_acceptance(diagnostics, acc_key, attempts_key):
    attempts = sum(item.get(attempts_key, 0) for item in diagnostics)
    if attempts <= 0:
        return None
    accepted = sum(item.get(acc_key, 0.0) * item.get(attempts_key, 0) for item in diagnostics)
    return float(accepted / attempts)


def method_acceptances(method_key, diagnostics):
    if method_key == "fixed_vae_gmm_mh":
        production = [item for item in diagnostics if item.get("phase") == "production"]
        return (
            weighted_acceptance(production, "vae_acceptance", "vae_attempts"),
            weighted_acceptance(production, "mh_acceptance", "mh_attempts"),
        )
    if method_key == "adaptive_vae_gmm_mh":
        return (
            weighted_acceptance(diagnostics, "vae_acceptance", "vae_attempts"),
            weighted_acceptance(diagnostics, "mh_acceptance", "mh_attempts"),
        )
    if method_key == "diffusion_mh":
        return (
            weighted_acceptance(diagnostics, "diffusion_acceptance", "diffusion_attempts"),
            weighted_acceptance(diagnostics, "mh_acceptance", "mh_attempts"),
        )
    return None, weighted_acceptance(diagnostics, "mh_acceptance", "mh_attempts")


def read_existing_wall_time(exp_dir, exp_nth, method_key):
    timing_path = exp_dir / method_key / f"{exp_nth}_{method_key}_timing.json"
    if timing_path.exists():
        timing = load_json(timing_path)
        return float(timing["wall_time_seconds"])

    summary_path = exp_dir / f"{exp_nth}_metrics_summary.csv"
    if not summary_path.exists():
        return None
    with open(summary_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("trace_pdf_path", "").endswith(f"{exp_nth}_{method_key}_trace.pdf"):
                return float(row["wall_time_seconds"])
    return None


def clean_axis(ax):
    ax.set_xlabel(r"$x_1$", fontsize=12)
    ax.set_ylabel(r"$x_2$", fontsize=12)
    ax.grid(False)
    ax.set_facecolor("white")
    ax.figure.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.8)


def save_trace_pdf(samples, path, max_points=10000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plot_samples = np.asarray(samples[: min(max_points, len(samples))])
    fig, ax = plt.subplots(figsize=(4.2, 3.6), facecolor="white")
    ax.plot(plot_samples[:, 0], plot_samples[:, 1], color="#0037ff", alpha=0.52, linewidth=0.50)
    ax.scatter(plot_samples[:, 0], plot_samples[:, 1], color="#0022cc", alpha=0.72, s=2.4, rasterized=True)
    clean_axis(ax)
    fig.tight_layout()
    try:
        fig.savefig(path, bbox_inches="tight")
    except PermissionError:
        fallback_path = path.with_name(f"{path.stem}_updated{path.suffix}")
        fig.savefig(fallback_path, bbox_inches="tight")
    plt.close(fig)


def save_sample_pdf(samples, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plot_samples = np.asarray(samples)
    fig, ax = plt.subplots(figsize=(4.2, 3.6), facecolor="white")
    ax.scatter(plot_samples[:, 0], plot_samples[:, 1], color="black", alpha=0.42, s=2.0, rasterized=True)
    clean_axis(ax)
    fig.tight_layout()
    try:
        fig.savefig(path, bbox_inches="tight")
    except PermissionError:
        fallback_path = path.with_name(f"{path.stem}_updated{path.suffix}")
        fig.savefig(fallback_path, bbox_inches="tight")
    plt.close(fig)


def save_combined_pdf(method_samples, path, plot_kind, max_points=10000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(1, len(method_samples), figsize=(12.0, 3.5), facecolor="white")
    for ax, (label, samples) in zip(axes, method_samples):
        if plot_kind == "trace":
            plot_samples = np.asarray(samples[: min(max_points, len(samples))])
            ax.plot(plot_samples[:, 0], plot_samples[:, 1], color="#0037ff", alpha=0.52, linewidth=0.50)
            ax.scatter(plot_samples[:, 0], plot_samples[:, 1], color="#0022cc", alpha=0.72, s=2.4, rasterized=True)
        else:
            plot_samples = np.asarray(samples)
            ax.scatter(plot_samples[:, 0], plot_samples[:, 1], color="black", alpha=0.42, s=2.0, rasterized=True)
        clean_axis(ax)
        ax.set_title(label, fontsize=11)
    fig.tight_layout()
    try:
        fig.savefig(path, bbox_inches="tight")
    except PermissionError:
        fallback_path = path.with_name(f"{path.stem}_updated{path.suffix}")
        fig.savefig(fallback_path, bbox_inches="tight")
    plt.close(fig)


def select_corner_samples(samples, max_samples=CORNER_MAX_SAMPLES, seed=0):
    samples = np.asarray(samples)
    if len(samples) <= max_samples:
        return samples
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples), size=max_samples, replace=False)
    idx.sort()
    return samples[idx]


def generate_true_samples(config, n_samples=TRUE_SAMPLE_COUNT, seed=42):
    rng = np.random.default_rng(seed)
    centers = np.asarray(config.target.modes, dtype=float)
    weights = (
        np.asarray(config.target.mode_weights, dtype=float)
        if config.target.mode_weights is not None
        else np.ones(len(centers), dtype=float)
    )
    weights /= weights.sum()
    assignments = rng.choice(len(centers), size=n_samples, p=weights)
    return centers[assignments] + rng.normal(0.0, 0.1, size=(n_samples, 2))


def save_corner_pdf(chains, path, labels=None, figure_size=7):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig = plotGTC(
        chains=chains,
        paramNames=[r"$x_1$", r"$x_2$"],
        chainLabels=labels,
        figureSize=figure_size,
        nContourLevels=3,
        nBins=50,
        paramRanges=((-0.75, 10.75), (-0.75, 10.75)),
        do1dPlots=True,
        customLabelFont={"family": "serif", "size": 14},
        customTickFont={"family": "serif", "size": 10},
        customLegendFont={"family": "serif", "size": 11},
        legendMarker="None",
    )
    try:
        fig.savefig(path, bbox_inches="tight")
    except PermissionError:
        fallback_path = Path(path).with_name(f"{Path(path).stem}_updated{Path(path).suffix}")
        fig.savefig(fallback_path, bbox_inches="tight")
    plt.close(fig)


def save_mode_occupancy_comparison(method_samples, config, path, radius=0.30):
    centers = np.asarray(config.target.modes, dtype=float)
    target_probs = (
        np.asarray(config.target.mode_weights, dtype=float)
        if config.target.mode_weights is not None
        else np.ones(len(centers), dtype=float)
    )
    target_probs /= target_probs.sum()

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.0), sharex=True, sharey=True, facecolor="white")
    mode_numbers = np.arange(1, len(centers) + 1)
    for ax, (label, samples) in zip(axes.flat, method_samples):
        distances = np.linalg.norm(np.asarray(samples)[:, None, :] - centers[None, :, :], axis=2)
        nearest = np.argmin(distances, axis=1)
        min_distances = distances[np.arange(len(nearest)), nearest]
        counts = np.bincount(nearest[min_distances < radius], minlength=len(centers))
        probs = counts / max(counts.sum(), 1)
        tv = 0.5 * np.abs(probs - target_probs).sum()
        coverage = np.count_nonzero(counts)
        ax.bar(mode_numbers, probs, width=0.78, color="#0891b2", alpha=0.82)
        ax.plot(mode_numbers, target_probs, color="black", marker="x", linewidth=0.8, markersize=5)
        ax.set_title(f"{label}: coverage={coverage}/20, TV={tv:.3f}", fontsize=10)
        ax.set_xticks(mode_numbers)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(False)
        ax.set_facecolor("white")
    for ax in axes[:, 0]:
        ax.set_ylabel("Within-radius proportion")
    for ax in axes[-1, :]:
        ax.set_xlabel("Mode")
    fig.tight_layout()
    try:
        fig.savefig(path, bbox_inches="tight")
    except PermissionError:
        fallback_path = Path(path).with_name(f"{Path(path).stem}_updated{Path(path).suffix}")
        fig.savefig(fallback_path, bbox_inches="tight")
    plt.close(fig)


def compute_acf_1d(series, max_lag=ACF_MAX_LAG):
    values = np.asarray(series, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot compute ACF for an empty series.")
    if values.size == 1:
        return np.ones(1)

    max_lag = min(max_lag, values.size - 1)
    centered = values - np.mean(values)
    if np.allclose(centered, 0.0):
        return np.ones(max_lag + 1)

    fft_size = 1 << (2 * values.size - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    autocov = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)[: values.size]
    autocov /= np.arange(values.size, 0, -1)
    return autocov[: max_lag + 1] / autocov[0]


def save_acf_pdf(method_series, path, max_lag=ACF_MAX_LAG):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(1, len(method_series), figsize=(12.0, 3.5), sharey=True, facecolor="white")
    if len(method_series) == 1:
        axes = [axes]

    for idx, (ax, (label, series)) in enumerate(zip(axes, method_series)):
        acf = compute_acf_1d(series, max_lag=max_lag)
        lags = np.arange(acf.size)
        ax.vlines(lags, 0.0, acf, color="#1f5fbf", alpha=0.95, linewidth=1.25)
        ax.plot(lags, acf, color="#0b3d91", linewidth=1.0)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(label, fontsize=12)
        ax.set_xlabel("Lag", fontsize=11)
        if idx == 0:
            ax.set_ylabel("ACF", fontsize=11)
        ax.set_xlim(0, max(1, acf.size - 1))
        ax.set_ylim(-0.05, 1.05)
        ax.grid(False)
        ax.set_facecolor("white")
        ax.tick_params(labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.8)

    fig.tight_layout()
    save_path = Path(path)
    try:
        fig.savefig(save_path, bbox_inches="tight")
    except PermissionError:
        save_path = save_path.with_name(f"{save_path.stem}_updated{save_path.suffix}")
        fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return str(save_path)


def average_rows(rows):
    numeric_fields = [
        "initial_training_samples",
        "burnin",
        "warmup_samples",
        "trim_start",
        "n_full_samples",
        "n_post_burnin_samples",
        "wall_time_seconds",
        "sampler_time_seconds",
        "warmup_seconds",
        "production_seconds",
        "proposal_updates",
        "mean_ess",
        "min_ess",
        "max_ess",
        "mean_ess_per_wall_second",
        "mean_ess_per_sampler_second",
        "mode_coverage_nearest",
        "mode_coverage_within_radius",
        "mode_tv_distance_nearest",
        "mode_tv_distance_within_radius",
        "mode_transition_rate",
        "repeat_rate",
        "global_acceptance",
        "local_mh_acceptance",
    ]
    averaged = []
    for method_key, method_label, algorithm, vae_model in METHODS:
        method_rows = [row for row in rows if row["method"] == method_label]
        avg = {"exp_nth": "average", "method": method_label, "algorithm": algorithm, "vae_model": vae_model}
        for field in numeric_fields:
            values = [row[field] for row in method_rows if row[field] not in (None, "")]
            avg[field] = float(np.mean(values)) if values else None
        averaged.append(avg)
    return averaged


def main():
    burnin = 10000
    config = load_config("gaussian20mode", vae_model="gmm")
    initial_training_samples = len(config.target.modes) * config.target.initial_samples_per_mode

    all_rows = []
    for exp_idx in range(1, N_REPEATS + 1):
        exp_nth = f"exp_{exp_idx}th"
        exp_seed = BASE_SEED + exp_idx
        exp_dir = OUT_ROOT / exp_nth
        exp_rows = []
        trace_samples = []
        sample_scatter = []
        combined_chains = []
        combined_labels = []
        acf_series = []

        print(f"Reprocessing {exp_nth}")
        for method_idx, (method_key, method_label, algorithm, vae_model) in enumerate(METHODS):
            method_dir = exp_dir / method_key
            full_samples_path = method_dir / f"{exp_nth}_{method_key}_full.npy"
            samples_path = method_dir / f"{exp_nth}_{method_key}.npy"
            metrics_path = method_dir / f"{exp_nth}_{method_key}_metrics.json"
            diagnostics_path = method_dir / f"{exp_nth}_{method_key}_diagnostics.json"
            config_path = method_dir / f"{exp_nth}_{method_key}_config.json"
            trace_pdf_path = method_dir / f"{exp_nth}_{method_key}_trace.pdf"
            sample_pdf_path = method_dir / f"{exp_nth}_{method_key}_samples.pdf"
            corner_pdf_path = method_dir / f"{exp_nth}_{method_key}_corner.pdf"
            combined_corner_pdf_path = exp_dir / f"{exp_nth}_corner_comparison.pdf"
            mode_occupancy_pdf_path = exp_dir / f"{exp_nth}_mode_occupancy_comparison.pdf"

            full_samples = np.load(full_samples_path)
            saved_config = load_json(config_path)
            method_warmup = int(saved_config["run"].get("warmup_samples", 0))
            if method_key == "rmh":
                trim_start = burnin
            elif method_key == "fixed_vae_gmm_mh":
                trim_start = method_warmup
                if len(full_samples) != int(saved_config["run"]["nsamples"]):
                    raise ValueError(f"Unexpected fixed full-chain length: {full_samples_path}")
            else:
                trim_start = initial_training_samples + burnin
            samples = full_samples[trim_start:]
            np.save(samples_path, samples)

            metrics = ess_analysis(samples)
            metrics.update(mode_metrics(config, samples))
            metrics["burnin"] = 0 if method_key == "fixed_vae_gmm_mh" else burnin
            metrics["warmup_samples"] = method_warmup if method_key == "fixed_vae_gmm_mh" else 0
            metrics["initial_training_samples"] = initial_training_samples if method_key != "rmh" else 0
            metrics["trim_start"] = trim_start
            save_json(metrics, metrics_path)

            diagnostics = load_json(diagnostics_path)
            s_time = sampler_time(diagnostics)
            is_fixed = method_key == "fixed_vae_gmm_mh"
            warmup_seconds = diagnostics[-1].get("warmup_seconds") if is_fixed and diagnostics else None
            production_seconds = diagnostics[-1].get("production_seconds") if is_fixed and diagnostics else None
            proposal_updates = 1 + sum(item.get("phase") == "warmup" for item in diagnostics) if is_fixed else None
            global_acc, local_acc = method_acceptances(method_key, diagnostics)
            wall_time = read_existing_wall_time(exp_dir, exp_nth, method_key)

            save_trace_pdf(samples, trace_pdf_path)
            save_sample_pdf(samples, sample_pdf_path)
            trace_samples.append((method_label, samples))
            sample_scatter.append((method_label, samples))
            corner_samples = select_corner_samples(samples, seed=exp_seed + method_idx)
            save_corner_pdf([corner_samples], corner_pdf_path, labels=None, figure_size=7)
            combined_chains.append(corner_samples)
            combined_labels.append(method_label)
            acf_series.append((method_label, samples[:, 0]))

            mean_ess = float(metrics["mean_ess"])
            row = {
                "exp_nth": exp_nth,
                "method": method_label,
                "algorithm": algorithm,
                "vae_model": vae_model,
                "seed": exp_seed,
                "initial_training_samples": initial_training_samples if method_key != "rmh" else 0,
                "burnin": 0 if method_key == "fixed_vae_gmm_mh" else burnin,
                "warmup_samples": method_warmup if method_key == "fixed_vae_gmm_mh" else 0,
                "trim_start": trim_start,
                "n_full_samples": int(full_samples.shape[0]),
                "n_post_burnin_samples": int(samples.shape[0]),
                "wall_time_seconds": wall_time,
                "sampler_time_seconds": s_time,
                "warmup_seconds": warmup_seconds,
                "production_seconds": production_seconds,
                "proposal_updates": proposal_updates,
                "mean_ess": mean_ess,
                "min_ess": float(metrics["min_ess"]),
                "max_ess": float(metrics["max_ess"]),
                "mean_ess_per_wall_second": mean_ess / wall_time if wall_time else None,
                "mean_ess_per_sampler_second": mean_ess / s_time if s_time else None,
                "mode_coverage_nearest": metrics.get("mode_coverage_nearest"),
                "mode_coverage_within_radius": metrics.get("mode_coverage_within_radius"),
                "mode_tv_distance_nearest": metrics.get("mode_tv_distance_nearest"),
                "mode_tv_distance_within_radius": metrics.get("mode_tv_distance_within_radius"),
                "mode_transition_rate": metrics.get("mode_transition_rate"),
                "repeat_rate": metrics.get("repeat_rate"),
                "global_acceptance": global_acc,
                "local_mh_acceptance": local_acc,
                "samples_path": str(samples_path),
                "full_samples_path": str(full_samples_path),
                "metrics_path": str(metrics_path),
                "diagnostics_path": str(diagnostics_path),
                "trace_pdf_path": str(trace_pdf_path),
                "sample_pdf_path": str(sample_pdf_path),
                "corner_pdf_path": str(corner_pdf_path),
                "combined_corner_pdf_path": str(combined_corner_pdf_path),
                "mode_occupancy_pdf_path": str(mode_occupancy_pdf_path),
                "acf_pdf_path": "",
            }
            exp_rows.append(row)
            all_rows.append(row)

        save_combined_pdf(trace_samples, exp_dir / f"{exp_nth}_trace_comparison.pdf", plot_kind="trace")
        save_combined_pdf(sample_scatter, exp_dir / f"{exp_nth}_samples_comparison.pdf", plot_kind="samples")
        true_samples = generate_true_samples(config, seed=exp_seed + 10000)
        combined_chains.append(select_corner_samples(true_samples, seed=exp_seed + 99))
        combined_labels.append("True target")
        save_corner_pdf(combined_chains, exp_dir / f"{exp_nth}_corner_comparison.pdf", labels=combined_labels, figure_size=8)
        save_mode_occupancy_comparison(
            sample_scatter,
            config,
            exp_dir / f"{exp_nth}_mode_occupancy_comparison.pdf",
        )
        acf_pdf_path = save_acf_pdf(acf_series, exp_dir / f"{exp_nth}_acf_comparison.pdf")
        for row in exp_rows:
            row["acf_pdf_path"] = acf_pdf_path
        write_rows_csv(exp_dir / f"{exp_nth}_metrics_summary.csv", exp_rows)
        save_json(exp_rows, exp_dir / f"{exp_nth}_metrics_summary.json")

    averages = average_rows(all_rows)
    write_rows_csv(OUT_ROOT / "gaussian20mode_repeats_metrics_by_exp.csv", all_rows)
    save_json(all_rows, OUT_ROOT / "gaussian20mode_repeats_metrics_by_exp.json")

    average_fields = ["exp_nth", "method", "algorithm", "vae_model"] + [
        field for field in SUMMARY_FIELDS if field not in {"exp_nth", "method", "algorithm", "vae_model"}
        and field in averages[0]
    ]
    write_rows_csv(OUT_ROOT / "gaussian20mode_repeats_metrics_average.csv", averages, fieldnames=average_fields)
    save_json(averages, OUT_ROOT / "gaussian20mode_repeats_metrics_average.json")

    print("Postprocess finished")
    print(OUT_ROOT / "gaussian20mode_repeats_metrics_by_exp.csv")
    print(OUT_ROOT / "gaussian20mode_repeats_metrics_average.csv")


if __name__ == "__main__":
    main()

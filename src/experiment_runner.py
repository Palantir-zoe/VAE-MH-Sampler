from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.algorithms.diffusion_mh_sampler import Diffusion_MH
from src.algorithms.fixed_vae_mh_sampler import FixedVAE_MH
from src.algorithms.pure_mh import PureMH
from src.algorithms.adaptive_vae_mh_sampler import AdaptiveVAE_MH
from src.evaluate import ess_analysis, plot_2d_corner_gtc, plot_corner_10d
from src.experiment_config import (
    ExperimentConfig,
    config_to_dict,
    get_experiment_config,
    mode_array,
    target_function,
)
from src.utils import generate_initial_samples, save_dict_as_json

plt.rcParams["text.usetex"] = False
plt.rcParams.update(
    {
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    }
)

AlgorithmName = Literal["adaptive_vae_mh", "fixed_vae_mh", "diffusion_mh", "pure_mh"]


CROWDING_MODE_FILES = {
    "gaussian2d": "negated_gaussian_2d_cluster.npy",
    "t2d": "negated_t_student_2d_cluster.npy",
    "gaussian10d": "negated_gaussian_10d_cluster.npy",
    "gaussian20mode": "negated_gaussian_20mode_for_optimize_cluster.npy",
}


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def save_json(data, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def crowding_mode_result_path(config: ExperimentConfig) -> str | None:
    filename = CROWDING_MODE_FILES.get(config.target.name)
    if filename is None:
        return None
    return os.path.join(config.output.root, "mode_results", filename)


def load_crowding_modes(config: ExperimentConfig) -> np.ndarray | None:
    path = crowding_mode_result_path(config)
    if path is None or not os.path.exists(path):
        return None

    modes = np.asarray(np.load(path), dtype=float)
    if modes.ndim == 1:
        modes = modes.reshape(1, -1)
    if modes.ndim != 2 or modes.shape[1] != config.target.dim:
        raise ValueError(
            f"CrowdingDE mode file {path} has shape {modes.shape}, "
            f"but expected (*, {config.target.dim})."
        )
    return modes


def initialization_mode_array(config: ExperimentConfig) -> np.ndarray:
    modes = load_crowding_modes(config)
    if modes is not None:
        print(f"Using CrowdingDE mode estimates from {crowding_mode_result_path(config)}")
        return modes

    path = crowding_mode_result_path(config)
    if path is None:
        raise ValueError(f"No CrowdingDE mode-result file is configured for target {config.target.name!r}.")
    raise FileNotFoundError(
        f"CrowdingDE mode estimates were not found at {path}. "
        "Run `python -m src.optimization.mode_find` before running mode-informed samplers."
    )


def override_vae_model(config: ExperimentConfig, vae_model: str | None) -> ExperimentConfig:
    if vae_model is None:
        return config

    vae_model = vae_model.lower()
    vae = replace(config.vae, model=vae_model)
    if vae_model == "standard":
        vae = replace(
            vae,
            flow_type=None,
            num_flows=0,
            n_components=None,
            assignment_weight=0.0,
            assignment_mode="soft",
            balanced_components=False,
            component_probs="learned",
            use_crowding_modes_as_component_centers=False,
        )
    elif vae_model == "flow":
        vae = replace(
            vae,
            flow_type=vae.flow_type or "NeuralSpline",
            num_flows=vae.num_flows or 2,
            n_components=None,
            assignment_weight=0.0,
            assignment_mode="soft",
            balanced_components=False,
            component_probs="learned",
            use_crowding_modes_as_component_centers=False,
        )
    elif vae_model == "gmm":
        n_components = vae.n_components or len(config.target.modes)
        vae = replace(
            vae,
            flow_type=None,
            num_flows=0,
            n_components=n_components,
            use_crowding_modes_as_component_centers=True,
            balanced_components=True,
            assignment_mode="hard",
            component_probs="uniform",
        )
    else:
        raise ValueError("vae_model must be one of: standard, flow, gmm")
    return replace(config, vae=vae)


def load_config(
    name: str,
    vae_model: str | None = None,
    epochs: int | None = None,
    flow_type: str | None = None,
    num_flows: int | None = None,
    training_window: int | None = None,
    kde_bandwidth: float | None = None,
    global_proposal_prob: float | None = None,
    proposal_pool_size: int | None = None,
    diffusion_bins: int | str | None = None,
    decoder_likelihood: str | None = None,
    decoder_df: float | None = None,
    decoder_scale: float | None = None,
    vae_objective: str | None = None,
    iwae_samples: int | None = None,
    warmup_samples: int | None = None,
    adaptation_interval: int | None = None,
) -> ExperimentConfig:
    config = get_experiment_config(name)
    config = override_vae_model(config, vae_model)
    if epochs is not None:
        config = replace(config, vae=replace(config.vae, epochs=epochs))
    if flow_type is not None:
        config = replace(config, vae=replace(config.vae, flow_type=flow_type))
    if num_flows is not None:
        config = replace(config, vae=replace(config.vae, num_flows=num_flows))
    if training_window is not None:
        config = replace(config, run=replace(config.run, training_window=training_window))
    if kde_bandwidth is not None:
        config = replace(config, proposal=replace(config.proposal, kde_bandwidth=kde_bandwidth))
    if global_proposal_prob is not None:
        config = replace(config, proposal=replace(config.proposal, global_proposal_prob=global_proposal_prob))
    if proposal_pool_size is not None:
        config = replace(config, proposal=replace(config.proposal, proposal_pool_size=proposal_pool_size))
    if diffusion_bins is not None:
        config = replace(config, diffusion=replace(config.diffusion, bins=diffusion_bins))
    if decoder_likelihood is not None:
        config = replace(config, vae=replace(config.vae, decoder_likelihood=decoder_likelihood))
    if decoder_df is not None:
        config = replace(config, vae=replace(config.vae, decoder_df=decoder_df))
    if decoder_scale is not None:
        config = replace(config, vae=replace(config.vae, decoder_scale=decoder_scale))
    if vae_objective is not None:
        objective = str(vae_objective).replace("-", "_").lower()
        if objective not in {"elbo", "iwae"}:
            raise ValueError("vae_objective must be one of: elbo, iwae")
        config = replace(config, vae=replace(config.vae, objective=objective))
    if iwae_samples is not None:
        if iwae_samples < 1:
            raise ValueError("iwae_samples must be at least 1")
        config = replace(config, vae=replace(config.vae, iwae_samples=iwae_samples))
    if warmup_samples is not None:
        if warmup_samples < 1:
            raise ValueError("warmup_samples must be at least 1")
        config = replace(config, run=replace(config.run, warmup_samples=warmup_samples))
    if adaptation_interval is not None:
        if adaptation_interval < 1:
            raise ValueError("adaptation_interval must be at least 1")
        config = replace(config, run=replace(config.run, adaptation_interval=adaptation_interval))
    return config


def make_initial_samples(config: ExperimentConfig) -> np.ndarray:
    rng = np.random.default_rng(config.run.seed)
    return generate_initial_samples(
        modes=initialization_mode_array(config),
        cov_scale=config.target.initial_cov_scale,
        samples_per_mode=config.target.initial_samples_per_mode,
        rng=rng,
    )


def build_adaptive_vae_mh(config: ExperimentConfig, initial_samples: np.ndarray) -> AdaptiveVAE_MH:
    component_centers = None
    if config.vae.model == "gmm" and config.vae.use_crowding_modes_as_component_centers:
        component_centers = initialization_mode_array(config)
        if config.vae.n_components is not None and len(component_centers) != config.vae.n_components:
            raise ValueError(
                f"Expected {config.vae.n_components} component centers, "
                f"but CrowdingDE initialization provides {len(component_centers)}."
            )

    return AdaptiveVAE_MH(
        target_pdf=target_function(config),
        initial_samples=initial_samples,
        dim=config.target.dim,
        latent_dim=config.vae.latent_dim,
        flow_type=config.vae.flow_type,
        num_flows=config.vae.num_flows,
        stepsize_pureMH=config.random_walk.stepsize,
        epochs=config.vae.epochs,
        retrain_steps=config.run.retrain_steps,
        samples_per_retrain=config.run.samples_per_retrain,
        seed=config.run.seed,
        training_window=config.run.training_window,
        kde_bandwidth=config.proposal.kde_bandwidth,
        hidden_dim=config.vae.hidden_dim,
        vae_model=config.vae.model,
        n_components=config.vae.n_components,
        component_centers=component_centers,
        assignment_weight=config.vae.assignment_weight,
        assignment_mode=config.vae.assignment_mode,
        proposal_pool_size=config.proposal.proposal_pool_size,
        balanced_components=config.vae.balanced_components,
        component_probs=config.vae.component_probs,
        global_proposal_prob=config.proposal.global_proposal_prob,
        decoder_likelihood=config.vae.decoder_likelihood,
        decoder_df=config.vae.decoder_df,
        decoder_scale=config.vae.decoder_scale,
        vae_objective=config.vae.objective,
        iwae_samples=config.vae.iwae_samples,
    )


def build_fixed_vae_mh(config: ExperimentConfig, initial_samples: np.ndarray) -> FixedVAE_MH:
    """Build Fixed VAE-MH with warm-up-only adaptation."""
    component_centers = None
    if config.vae.model == "gmm" and config.vae.use_crowding_modes_as_component_centers:
        component_centers = initialization_mode_array(config)
        if config.vae.n_components is not None and len(component_centers) != config.vae.n_components:
            raise ValueError(
                f"Expected {config.vae.n_components} component centers, "
                f"but CrowdingDE initialization provides {len(component_centers)}."
            )

    production_samples = config.run.nsamples - config.run.warmup_samples
    if production_samples < 1:
        raise ValueError("run.warmup_samples must be smaller than run.nsamples")

    return FixedVAE_MH(
        target_pdf=target_function(config),
        initial_samples=initial_samples,
        dim=config.target.dim,
        latent_dim=config.vae.latent_dim,
        flow_type=config.vae.flow_type,
        num_flows=config.vae.num_flows,
        stepsize_pureMH=config.random_walk.stepsize,
        epochs=config.vae.epochs,
        retrain_steps=0,
        samples_per_retrain=config.run.adaptation_interval,
        seed=config.run.seed,
        training_window=config.run.training_window,
        kde_bandwidth=config.proposal.kde_bandwidth,
        hidden_dim=config.vae.hidden_dim,
        vae_model=config.vae.model,
        n_components=config.vae.n_components,
        component_centers=component_centers,
        assignment_weight=config.vae.assignment_weight,
        assignment_mode=config.vae.assignment_mode,
        proposal_pool_size=config.proposal.proposal_pool_size,
        balanced_components=config.vae.balanced_components,
        component_probs=config.vae.component_probs,
        global_proposal_prob=config.proposal.global_proposal_prob,
        decoder_likelihood=config.vae.decoder_likelihood,
        decoder_df=config.vae.decoder_df,
        decoder_scale=config.vae.decoder_scale,
        vae_objective=config.vae.objective,
        iwae_samples=config.vae.iwae_samples,
        nsamples=production_samples,
        warmup_samples=config.run.warmup_samples,
        adaptation_interval=config.run.adaptation_interval,
    )


def build_diffusion_mh(config: ExperimentConfig, initial_samples: np.ndarray) -> Diffusion_MH:
    return Diffusion_MH(
        target=target_function(config),
        nsamples=config.run.nsamples,
        dim=config.target.dim,
        stepsize_pureMH=config.random_walk.stepsize,
        initial_samples=initial_samples,
        retrains=config.run.retrain_steps,
        samples_per_retrain=config.run.samples_per_retrain,
        nsteps=config.diffusion.nsteps,
        bins=config.diffusion.bins,
        noise_width=config.diffusion.noise_width,
        seed=config.run.seed,
        beta_1=config.diffusion.beta_1,
        beta_2=config.diffusion.beta_2,
        training_window=config.run.training_window,
        proposal_pool_size=config.proposal.proposal_pool_size,
        global_proposal_prob=config.proposal.global_proposal_prob,
    )


def build_pure_mh(config: ExperimentConfig) -> PureMH:
    return PureMH(
        target=target_function(config),
        nsamples=config.run.nsamples,
        dim=config.target.dim,
        stepsize_pureMH=config.random_walk.stepsize,
        seed=config.run.seed,
    )


def output_paths(config: ExperimentConfig, algorithm: AlgorithmName) -> dict[str, str]:
    root = config.output.root
    prefix = f"{config.name}_{algorithm}"
    if algorithm in {"adaptive_vae_mh", "fixed_vae_mh"}:
        prefix = f"{prefix}_{config.vae.model}"
        if config.vae.num_flows > 0:
            prefix = f"{prefix}_{config.vae.flow_type}_nf{config.vae.num_flows}"
        if config.vae.decoder_likelihood != "gaussian":
            scale_tag = str(config.vae.decoder_scale).replace(".", "p")
            df_tag = str(config.vae.decoder_df).replace(".", "p")
            prefix = f"{prefix}_{config.vae.decoder_likelihood}_df{df_tag}_s{scale_tag}"
        if config.vae.objective != "elbo":
            prefix = f"{prefix}_{config.vae.objective}_K{config.vae.iwae_samples}"
        if algorithm == "fixed_vae_mh":
            prefix = f"{prefix}_wu{config.run.warmup_samples}_ai{config.run.adaptation_interval}"
    paths = {
        "config": os.path.join(root, "configs", f"{prefix}_config.json"),
        "full_samples": os.path.join(root, "raw_samples", f"{prefix}_full.npy"),
        "samples": os.path.join(root, "raw_samples", f"{prefix}.npy"),
        "metrics": os.path.join(root, "metric", f"{prefix}_ess.json"),
        "diagnostics": os.path.join(root, "diagnostics", f"{prefix}_diagnostics.json"),
        "traceplot": os.path.join(root, "figures", f"{prefix}_postburnin_trace_first10000.png"),
        "traceplot_pdf": os.path.join(root, "figures", f"{prefix}_postburnin_trace_first10000.pdf"),
        "scatter": os.path.join(root, "figures", f"{prefix}_postburnin_scatter.png"),
        "scatter_pdf": os.path.join(root, "figures", f"{prefix}_postburnin_scatter.pdf"),
        "coordinate_trace": os.path.join(root, "figures", f"{prefix}_postburnin_coordinate_trace_first10000.png"),
        "coordinate_trace_pdf": os.path.join(root, "figures", f"{prefix}_postburnin_coordinate_trace_first10000.pdf"),
        "mode_trace": os.path.join(root, "figures", f"{prefix}_postburnin_mode_trace_first10000.png"),
        "mode_trace_pdf": os.path.join(root, "figures", f"{prefix}_postburnin_mode_trace_first10000.pdf"),
        "mode_occupancy": os.path.join(root, "figures", f"{prefix}_postburnin_mode_occupancy.png"),
        "mode_occupancy_pdf": os.path.join(root, "figures", f"{prefix}_postburnin_mode_occupancy.pdf"),
        "cumulative_mode_coverage": os.path.join(root, "figures", f"{prefix}_postburnin_cumulative_mode_coverage.png"),
        "cumulative_mode_coverage_pdf": os.path.join(root, "figures", f"{prefix}_postburnin_cumulative_mode_coverage.pdf"),
        "acceptance_diagnostics": os.path.join(root, "figures", f"{prefix}_acceptance_diagnostics.png"),
        "acceptance_diagnostics_pdf": os.path.join(root, "figures", f"{prefix}_acceptance_diagnostics.pdf"),
    }
    if config.target.dim in {2, 10}:
        paths.update(
            {
                "corner": os.path.join(root, "figures", f"{prefix}_corner.png"),
                "corner_pdf": os.path.join(root, "figures", f"{prefix}_corner.pdf"),
            }
        )
    return paths


def trim_burnin(config: ExperimentConfig, samples: np.ndarray, algorithm: AlgorithmName) -> np.ndarray:
    if algorithm == "fixed_vae_mh":
        return samples[config.run.warmup_samples :]
    if algorithm in {"adaptive_vae_mh", "diffusion_mh"}:
        return samples[config.target.burnin_and_initial :]
    return samples[config.target.burn_in :]


def mode_radius(config: ExperimentConfig) -> float | None:
    if config.target.name == "gaussian20mode":
        return 0.30
    return None


def nearest_mode_indices(samples: np.ndarray, modes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = np.linalg.norm(samples[:, None, :] - modes[None, :, :], axis=2)
    nearest = np.argmin(distances, axis=1)
    min_distances = distances[np.arange(len(samples)), nearest]
    return nearest, min_distances


def mode_metrics(config: ExperimentConfig, samples: np.ndarray) -> dict:
    if len(samples) == 0 or len(config.target.modes) == 0:
        return {}

    modes = mode_array(config)
    if samples.shape[1] != modes.shape[1]:
        return {}

    nearest, min_distances = nearest_mode_indices(samples, modes)
    counts = np.bincount(nearest, minlength=len(modes))
    probs = counts / max(counts.sum(), 1)
    target_probs = np.asarray(config.target.mode_weights, dtype=float) if config.target.mode_weights is not None else np.ones(len(modes))
    target_probs = target_probs / target_probs.sum()
    transitions = np.sum(nearest[1:] != nearest[:-1]) if len(nearest) > 1 else 0
    steps = np.linalg.norm(np.diff(samples, axis=0), axis=1) if len(samples) > 1 else np.array([])

    metrics = {
        "mode_coverage_nearest": int(np.count_nonzero(counts)),
        "mode_counts_nearest": counts.tolist(),
        "mode_target_probs": target_probs.tolist(),
        "mode_tv_distance_nearest": float(0.5 * np.abs(probs - target_probs).sum()),
        "mode_transition_count": int(transitions),
        "mode_transition_rate": float(transitions / max(len(nearest) - 1, 1)),
        "mean_nearest_mode_distance": float(np.mean(min_distances)),
        "median_nearest_mode_distance": float(np.median(min_distances)),
        "nearest_mode_distance_q90": float(np.quantile(min_distances, 0.90)),
        "nearest_mode_distance_q95": float(np.quantile(min_distances, 0.95)),
        "nearest_mode_distance_q99": float(np.quantile(min_distances, 0.99)),
        "nearest_mode_tail_prob_gt3": float(np.mean(min_distances > 3.0)),
        "nearest_mode_tail_prob_gt4": float(np.mean(min_distances > 4.0)),
        "nearest_mode_tail_prob_gt5": float(np.mean(min_distances > 5.0)),
    }

    if len(steps) > 0:
        metrics.update(
            {
                "repeat_rate": float(np.mean(steps < 1e-12)),
                "mean_step_distance": float(np.mean(steps)),
                "median_step_distance": float(np.median(steps)),
            }
        )

    radius = mode_radius(config)
    if radius is not None:
        in_radius = min_distances < radius
        radius_counts = np.bincount(nearest[in_radius], minlength=len(modes))
        radius_probs = radius_counts / max(radius_counts.sum(), 1)
        metrics.update(
            {
                "mode_radius": float(radius),
                "mode_coverage_within_radius": int(np.count_nonzero(radius_counts)),
                "mode_counts_within_radius": radius_counts.tolist(),
                "mode_tv_distance_within_radius": float(0.5 * np.abs(radius_probs - target_probs).sum()),
                "within_mode_radius_fraction": float(np.mean(in_radius)),
            }
        )

    return metrics


def plot_postburnin_trace(config: ExperimentConfig, samples: np.ndarray, path_png: str, path_pdf: str) -> None:
    if len(samples) == 0 or samples.shape[1] < 2:
        return

    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    plot_samples = samples[: min(10000, len(samples))]
    modes = mode_array(config)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(plot_samples[:, 0], plot_samples[:, 1], linewidth=0.35, alpha=0.65, color="#2563eb")
    ax.scatter(plot_samples[:, 0], plot_samples[:, 1], s=3, alpha=0.35, color="#2563eb")
    if modes.shape[1] >= 2:
        ax.scatter(modes[:, 0], modes[:, 1], marker="x", s=42, color="black", linewidths=1.4, label="mode centers")
        ax.legend(loc="best", fontsize=8)
    ax.set_title(f"{config.name}: post-burn-in trace, first {len(plot_samples)} samples")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_postburnin_scatter(config: ExperimentConfig, samples: np.ndarray, path_png: str, path_pdf: str) -> None:
    if len(samples) == 0 or samples.shape[1] < 2:
        return

    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    modes = mode_array(config)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(samples[:, 0], samples[:, 1], s=2, alpha=0.20, color="#dc2626", rasterized=True)
    if modes.shape[1] >= 2:
        ax.scatter(modes[:, 0], modes[:, 1], marker="x", s=42, color="black", linewidths=1.4, label="mode centers")
        ax.legend(loc="best", fontsize=8)
    ax.set_title(f"{config.name}: post-burn-in scatter, n={len(samples)}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_coordinate_trace(config: ExperimentConfig, samples: np.ndarray, path_png: str, path_pdf: str) -> None:
    if len(samples) == 0:
        return

    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    plot_samples = samples[: min(10000, len(samples))]
    dims_to_plot = min(samples.shape[1], 4)
    x = np.arange(len(plot_samples))

    fig, axes = plt.subplots(dims_to_plot, 1, figsize=(8, 1.8 * dims_to_plot), sharex=True)
    if dims_to_plot == 1:
        axes = [axes]
    for dim, ax in enumerate(axes):
        ax.plot(x, plot_samples[:, dim], linewidth=0.45, color="#2563eb")
        ax.set_ylabel(f"x{dim + 1}")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("post-burn-in iteration")
    fig.suptitle(f"{config.name}: coordinate trace, first {len(plot_samples)} samples", y=1.01)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def mode_assignments(config: ExperimentConfig, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if len(samples) == 0 or len(config.target.modes) == 0:
        return None
    modes = mode_array(config)
    if samples.shape[1] != modes.shape[1]:
        return None
    return nearest_mode_indices(samples, modes)


def plot_mode_trace(config: ExperimentConfig, samples: np.ndarray, path_png: str, path_pdf: str) -> None:
    assignments = mode_assignments(config, samples)
    if assignments is None:
        return

    nearest, _ = assignments
    plot_nearest = nearest[: min(10000, len(nearest))]
    os.makedirs(os.path.dirname(path_png), exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(np.arange(len(plot_nearest)), plot_nearest + 1, linewidth=0.5, color="#7c3aed")
    ax.scatter(np.arange(len(plot_nearest)), plot_nearest + 1, s=2, alpha=0.25, color="#7c3aed", rasterized=True)
    ax.set_title(f"{config.name}: nearest-mode trace, first {len(plot_nearest)} samples")
    ax.set_xlabel("post-burn-in iteration")
    ax.set_ylabel("nearest mode")
    ax.set_yticks(np.arange(1, len(config.target.modes) + 1))
    ax.tick_params(axis="y", labelsize=6)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_mode_occupancy(config: ExperimentConfig, samples: np.ndarray, path_png: str, path_pdf: str) -> None:
    assignments = mode_assignments(config, samples)
    if assignments is None:
        return

    nearest, _ = assignments
    counts = np.bincount(nearest, minlength=len(config.target.modes))
    probs = counts / max(counts.sum(), 1)
    target_probs = np.asarray(config.target.mode_weights, dtype=float) if config.target.mode_weights is not None else np.ones(len(config.target.modes))
    target_probs = target_probs / target_probs.sum()
    tv_distance = 0.5 * np.abs(probs - target_probs).sum()
    os.makedirs(os.path.dirname(path_png), exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(np.arange(1, len(probs) + 1), probs, color="#0891b2", alpha=0.85)
    ax.scatter(np.arange(1, len(probs) + 1), target_probs, color="black", s=24, marker="x", label="target weights")
    ax.set_title(f"{config.name}: mode occupancy, coverage={np.count_nonzero(counts)}/{len(counts)}, TV={tv_distance:.3f}")
    ax.set_xlabel("nearest mode")
    ax.set_ylabel("post-burn-in proportion")
    ax.set_xticks(np.arange(1, len(probs) + 1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative_mode_coverage(config: ExperimentConfig, samples: np.ndarray, path_png: str, path_pdf: str) -> None:
    assignments = mode_assignments(config, samples)
    if assignments is None:
        return

    nearest, _ = assignments
    seen = np.zeros(len(config.target.modes), dtype=bool)
    coverage = np.empty(len(nearest), dtype=int)
    for idx, mode_idx in enumerate(nearest):
        seen[mode_idx] = True
        coverage[idx] = int(np.count_nonzero(seen))

    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(np.arange(1, len(coverage) + 1), coverage, linewidth=1.1, color="#16a34a")
    ax.axhline(len(config.target.modes), color="black", linewidth=1.0, linestyle="--")
    ax.set_title(f"{config.name}: cumulative mode coverage")
    ax.set_xlabel("post-burn-in samples")
    ax.set_ylabel("covered modes")
    ax.set_ylim(0, len(config.target.modes) + 1)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_acceptance_diagnostics(config: ExperimentConfig, diagnostics: list[dict], path_png: str, path_pdf: str) -> None:
    if not diagnostics:
        return

    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    has_phases = any("phase" in item for item in diagnostics)
    iterations = (
        np.arange(1, len(diagnostics) + 1)
        if has_phases
        else np.array([item.get("iteration", idx + 1) for idx, item in enumerate(diagnostics)])
    )
    global_acceptance = np.array(
        [
            item.get("global_acceptance", item.get("vae_acceptance", item.get("diffusion_acceptance", np.nan)))
            for item in diagnostics
        ],
        dtype=float,
    )
    mh_acceptance = np.array([item.get("mh_acceptance", np.nan) for item in diagnostics], dtype=float)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(iterations, global_acceptance, marker="o", markersize=2.5, linewidth=1.0, label="global proposal")
    ax.plot(iterations, mh_acceptance, marker="o", markersize=2.5, linewidth=1.0, label="local random walk")
    ax.set_title(f"{config.name}: acceptance diagnostics")
    if has_phases:
        warmup_blocks = sum(item.get("phase") == "warmup" for item in diagnostics)
        if 0 < warmup_blocks < len(diagnostics):
            ax.axvline(warmup_blocks + 0.5, color="black", linestyle="--", linewidth=0.9, label="proposal fixed")
        ax.set_xlabel("diagnostic block")
    else:
        ax.set_xlabel("retrain iteration")
    ax.set_ylabel("acceptance rate")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_simple_2d_corner(samples: np.ndarray, path_png: str, path_pdf: str) -> None:
    os.makedirs(os.path.dirname(path_png), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(5.0, 5.0))
    axes[0, 0].hist(samples[:, 0], bins=50, color="#38bdf8", alpha=0.85)
    axes[1, 1].hist(samples[:, 1], bins=50, color="#38bdf8", alpha=0.85)
    axes[1, 0].scatter(samples[:, 0], samples[:, 1], s=2, alpha=0.15, color="#2563eb", rasterized=True)
    axes[0, 1].axis("off")

    axes[0, 0].set_ylabel("density")
    axes[1, 0].set_xlabel(r"$\theta_1$")
    axes[1, 0].set_ylabel(r"$\theta_2$")
    axes[1, 1].set_xlabel(r"$\theta_2$")
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_corner_if_supported(config: ExperimentConfig, samples: np.ndarray, paths: dict[str, str]) -> None:
    if config.target.dim not in {2, 10} or "corner" not in paths:
        return
    if len(samples) == 0 or samples.shape[1] != config.target.dim:
        return

    plt.rcParams["text.usetex"] = False
    corner_name = os.path.basename(paths["corner"])
    suffix = "_corner.png"
    prefix = corner_name[: -len(suffix)] if corner_name.endswith(suffix) else os.path.splitext(corner_name)[0]
    if config.target.dim == 10:
        plot_corner_10d(samples, save_dir=os.path.dirname(paths["corner"]), prefix=prefix, figsize=10)
    else:
        try:
            plot_2d_corner_gtc(
                samples,
                Ranges=((-20, 20), (-20, 20)),
                names=[r"$\theta_1$", r"$\theta_2$"],
                outdir=os.path.dirname(paths["corner"]),
                filename_prefix=f"{prefix}_corner",
            )
        except ValueError as exc:
            print(f"pygtc 2D corner failed ({exc}); writing simple corner fallback.")
            plot_simple_2d_corner(samples, paths["corner"], paths["corner_pdf"])
        print(f"Corner plot saved: {paths['corner']}")
    plt.rcParams["text.usetex"] = False
    plt.close("all")


def save_postburnin_figures(
    config: ExperimentConfig,
    samples: np.ndarray,
    paths: dict[str, str],
    diagnostics: list[dict] | None = None,
) -> None:
    plot_postburnin_trace(config, samples, paths["traceplot"], paths["traceplot_pdf"])
    plot_postburnin_scatter(config, samples, paths["scatter"], paths["scatter_pdf"])
    plot_coordinate_trace(config, samples, paths["coordinate_trace"], paths["coordinate_trace_pdf"])
    plot_mode_trace(config, samples, paths["mode_trace"], paths["mode_trace_pdf"])
    plot_mode_occupancy(config, samples, paths["mode_occupancy"], paths["mode_occupancy_pdf"])
    plot_cumulative_mode_coverage(
        config,
        samples,
        paths["cumulative_mode_coverage"],
        paths["cumulative_mode_coverage_pdf"],
    )
    if diagnostics is not None:
        plot_acceptance_diagnostics(config, diagnostics, paths["acceptance_diagnostics"], paths["acceptance_diagnostics_pdf"])
    plot_corner_if_supported(config, samples, paths)


def run_experiment(config: ExperimentConfig, algorithm: AlgorithmName = "adaptive_vae_mh", save: bool = True) -> dict:
    if algorithm == "adaptive_vae_mh":
        initial_samples = make_initial_samples(config)
        sampler = build_adaptive_vae_mh(config, initial_samples)
    elif algorithm == "fixed_vae_mh":
        initial_samples = make_initial_samples(config)
        sampler = build_fixed_vae_mh(config, initial_samples)
    elif algorithm == "diffusion_mh":
        initial_samples = make_initial_samples(config)
        sampler = build_diffusion_mh(config, initial_samples)
    elif algorithm == "pure_mh":
        sampler = build_pure_mh(config)
    else:
        raise ValueError(
            "algorithm must be one of: adaptive_vae_mh, fixed_vae_mh, diffusion_mh, pure_mh"
        )

    samples = np.asarray(sampler.run())
    if algorithm == "fixed_vae_mh" and getattr(sampler, "retained_samples", None) is not None:
        trimmed = np.asarray(sampler.retained_samples)
    else:
        trimmed = trim_burnin(config, samples, algorithm)
    diagnostics = getattr(sampler, "diagnostics", [])
    metrics = ess_analysis(trimmed) if len(trimmed) > 0 else {}
    metrics.update(mode_metrics(config, trimmed))

    paths = output_paths(config, algorithm)
    if save:
        save_json(config_to_dict(config), paths["config"])
        if config.output.save_raw_samples:
            os.makedirs(os.path.dirname(paths["full_samples"]), exist_ok=True)
            np.save(paths["full_samples"], samples)
            np.save(paths["samples"], trimmed)
        if config.output.save_metrics and metrics:
            save_dict_as_json(metrics, paths["metrics"])
        if config.output.save_diagnostics:
            save_json(diagnostics, paths["diagnostics"])
        save_postburnin_figures(config, trimmed, paths, diagnostics)

    return {
        "config": config,
        "algorithm": algorithm,
        "samples": samples,
        "trimmed_samples": trimmed,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "paths": paths,
        "phase_times": getattr(sampler, "phase_times", {}),
    }


def postprocess_saved_experiment(
    config: ExperimentConfig, algorithm: AlgorithmName = "adaptive_vae_mh"
) -> dict:
    """Regenerate metrics and figures from saved samples without running a sampler."""
    paths = output_paths(config, algorithm)
    if os.path.exists(paths["config"]):
        with open(paths["config"], "r", encoding="utf-8") as f:
            saved_config = json.load(f)
        expected_config = json.loads(json.dumps(config_to_dict(config), default=_json_default))
        if saved_config != expected_config:
            raise ValueError(
                f"Saved samples at {paths['samples']} were produced by a different configuration."
            )
    if os.path.exists(paths["samples"]):
        trimmed = np.load(paths["samples"])
        full_samples = np.load(paths["full_samples"]) if os.path.exists(paths["full_samples"]) else trimmed
    elif os.path.exists(paths["full_samples"]):
        full_samples = np.load(paths["full_samples"])
        trimmed = trim_burnin(config, full_samples, algorithm)
    else:
        raise FileNotFoundError(f"No saved samples found for prefix: {paths['samples']}")

    diagnostics = []
    if os.path.exists(paths["diagnostics"]):
        with open(paths["diagnostics"], "r", encoding="utf-8") as f:
            diagnostics = json.load(f)

    metrics = ess_analysis(trimmed) if len(trimmed) > 0 else {}
    metrics.update(mode_metrics(config, trimmed))
    if metrics:
        save_dict_as_json(metrics, paths["metrics"])
    save_postburnin_figures(config, trimmed, paths, diagnostics)

    return {
        "config": config,
        "algorithm": algorithm,
        "samples": full_samples,
        "trimmed_samples": trimmed,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "paths": paths,
    }


def run_named_experiment(
    name: str,
    algorithm: AlgorithmName = "adaptive_vae_mh",
    vae_model: str | None = None,
    epochs: int | None = None,
    flow_type: str | None = None,
    num_flows: int | None = None,
    training_window: int | None = None,
    kde_bandwidth: float | None = None,
    global_proposal_prob: float | None = None,
    proposal_pool_size: int | None = None,
    diffusion_bins: int | str | None = None,
    decoder_likelihood: str | None = None,
    decoder_df: float | None = None,
    decoder_scale: float | None = None,
    vae_objective: str | None = None,
    iwae_samples: int | None = None,
    warmup_samples: int | None = None,
    adaptation_interval: int | None = None,
    save: bool = True,
) -> dict:
    config = load_config(
        name,
        vae_model=vae_model,
        epochs=epochs,
        flow_type=flow_type,
        num_flows=num_flows,
        training_window=training_window,
        kde_bandwidth=kde_bandwidth,
        global_proposal_prob=global_proposal_prob,
        proposal_pool_size=proposal_pool_size,
        diffusion_bins=diffusion_bins,
        decoder_likelihood=decoder_likelihood,
        decoder_df=decoder_df,
        decoder_scale=decoder_scale,
        vae_objective=vae_objective,
        iwae_samples=iwae_samples,
        warmup_samples=warmup_samples,
        adaptation_interval=adaptation_interval,
    )
    return run_experiment(config, algorithm=algorithm, save=save)


def postprocess_named_experiment(
    name: str,
    algorithm: AlgorithmName = "adaptive_vae_mh",
    vae_model: str | None = None,
    epochs: int | None = None,
    flow_type: str | None = None,
    num_flows: int | None = None,
    training_window: int | None = None,
    kde_bandwidth: float | None = None,
    global_proposal_prob: float | None = None,
    proposal_pool_size: int | None = None,
    diffusion_bins: int | str | None = None,
    decoder_likelihood: str | None = None,
    decoder_df: float | None = None,
    decoder_scale: float | None = None,
    vae_objective: str | None = None,
    iwae_samples: int | None = None,
    warmup_samples: int | None = None,
    adaptation_interval: int | None = None,
) -> dict:
    config = load_config(
        name,
        vae_model=vae_model,
        epochs=epochs,
        flow_type=flow_type,
        num_flows=num_flows,
        training_window=training_window,
        kde_bandwidth=kde_bandwidth,
        global_proposal_prob=global_proposal_prob,
        proposal_pool_size=proposal_pool_size,
        diffusion_bins=diffusion_bins,
        decoder_likelihood=decoder_likelihood,
        decoder_df=decoder_df,
        decoder_scale=decoder_scale,
        vae_objective=vae_objective,
        iwae_samples=iwae_samples,
        warmup_samples=warmup_samples,
        adaptation_interval=adaptation_interval,
    )
    return postprocess_saved_experiment(config, algorithm=algorithm)

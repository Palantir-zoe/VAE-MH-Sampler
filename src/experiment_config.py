from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from src.targets import Gaussian_2D, Gaussian_10D, Gaussian_20mode, T_Student_2D


@dataclass(frozen=True)
class TargetConfig:
    name: str
    dim: int
    function_name: str
    modes: tuple[tuple[float, ...], ...]
    initial_cov_scale: float
    initial_samples_per_mode: int
    burn_in: int
    burnin_and_initial: int
    mode_weights: tuple[float, ...] | None = None


@dataclass(frozen=True)
class RunConfig:
    seed: int
    nsamples: int = 100000
    retrain_steps: int = 100
    samples_per_retrain: int = 1000
    training_window: int = 3000
    warmup_samples: int = 10000
    adaptation_interval: int = 1000


@dataclass(frozen=True)
class RandomWalkConfig:
    stepsize: float


@dataclass(frozen=True)
class ProposalDensityConfig:
    kde_bandwidth: float
    global_proposal_prob: float = 0.85
    proposal_pool_size: int = 10000


@dataclass(frozen=True)
class VAEConfig:
    model: str
    latent_dim: int
    hidden_dim: int
    epochs: int
    flow_type: str | None = None
    num_flows: int = 0
    n_components: int | None = None
    assignment_weight: float = 0.0
    assignment_mode: str = "soft"
    balanced_components: bool = True
    component_probs: str = "learned"
    use_crowding_modes_as_component_centers: bool = False
    decoder_likelihood: str = "gaussian"
    decoder_df: float = 5.0
    decoder_scale: float = 1.0
    objective: str = "elbo"
    iwae_samples: int = 5


@dataclass(frozen=True)
class DiffusionConfig:
    bins: int | str = "auto"
    nsteps: int = 20
    noise_width: float = 0.05
    beta_1: float = 0.1
    beta_2: float = 0.3


@dataclass(frozen=True)
class OutputConfig:
    root: str = "Results"
    save_raw_samples: bool = True
    save_metrics: bool = True
    save_diagnostics: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    target: TargetConfig
    run: RunConfig
    random_walk: RandomWalkConfig
    proposal: ProposalDensityConfig
    vae: VAEConfig
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    protocol_version: str = "proper-target-fixed-v1"


TARGET_FUNCTIONS: dict[str, Callable] = {
    "Gaussian_2D": Gaussian_2D,
    "T_Student_2D": T_Student_2D,
    "Gaussian_10D": Gaussian_10D,
    "Gaussian_20mode": Gaussian_20mode,
}


GAUSSIAN_20MODE_CENTERS = (
    (2.18, 5.76),
    (8.67, 9.59),
    (4.24, 8.48),
    (8.41, 1.68),
    (3.93, 8.82),
    (3.25, 3.47),
    (1.70, 0.50),
    (4.59, 5.60),
    (6.91, 5.81),
    (6.87, 5.40),
    (5.41, 2.65),
    (2.70, 7.88),
    (4.98, 3.70),
    (1.14, 2.39),
    (8.33, 9.50),
    (4.93, 1.50),
    (1.83, 0.09),
    (2.26, 0.31),
    (5.54, 6.86),
    (1.69, 8.11),
)


EXPERIMENTS: dict[str, ExperimentConfig] = {
    "gaussian2d": ExperimentConfig(
        name="gaussian2d",
        target=TargetConfig(
            name="gaussian2d",
            dim=2,
            function_name="Gaussian_2D",
            modes=((10.0, 0.0), (-10.0, 0.0)),
            initial_cov_scale=1.0,
            initial_samples_per_mode=100,
            burn_in=10000,
            burnin_and_initial=10200,
            mode_weights=(0.5, 0.5),
        ),
        random_walk=RandomWalkConfig(stepsize=1.2),
        run=RunConfig(seed=901),
        proposal=ProposalDensityConfig(kde_bandwidth=0.8),
        vae=VAEConfig(
            model="gmm",
            latent_dim=4,
            hidden_dim=128,
            epochs=15,
            num_flows=0,
            n_components=2,
            assignment_weight=0.0,
            assignment_mode="hard",
            balanced_components=True,
            component_probs="uniform",
            use_crowding_modes_as_component_centers=True,
        ),
    ),
    "t2d": ExperimentConfig(
        name="t2d",
        target=TargetConfig(
            name="t2d",
            dim=2,
            function_name="T_Student_2D",
            modes=((10.0, 0.0), (-10.0, 0.0)),
            initial_cov_scale=1.0,
            initial_samples_per_mode=100,
            burn_in=10000,
            burnin_and_initial=10200,
            mode_weights=(0.5, 0.5),
        ),
        run=RunConfig(seed=1001),
        random_walk=RandomWalkConfig(stepsize=1.2),
        proposal=ProposalDensityConfig(kde_bandwidth=0.8),
        vae=VAEConfig(
            model="gmm",
            latent_dim=4,
            hidden_dim=128,
            epochs=15,
            num_flows=0,
            n_components=2,
            assignment_weight=0.0,
            assignment_mode="hard",
            balanced_components=True,
            component_probs="uniform",
            use_crowding_modes_as_component_centers=True,
            decoder_likelihood="student_t",
            decoder_df=5.0,
            decoder_scale=0.8,
        ),
    ),
    "gaussian10d": ExperimentConfig(
        name="gaussian10d",
        target=TargetConfig(
            name="gaussian10d",
            dim=10,
            function_name="Gaussian_10D",
            modes=((8.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (-2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            initial_cov_scale=1.0,
            initial_samples_per_mode=100,
            burn_in=10000,
            burnin_and_initial=10200,
            mode_weights=(2.0 / 3.0, 1.0 / 3.0),
        ),
        run=RunConfig(seed=801),
        random_walk=RandomWalkConfig(stepsize=0.48),
        proposal=ProposalDensityConfig(kde_bandwidth=1.0),
        vae=VAEConfig(
            model="gmm",
            latent_dim=4,
            hidden_dim=64,
            epochs=20,
            num_flows=0,
            n_components=2,
            assignment_weight=0.2,
            assignment_mode="hard",
            balanced_components=True,
            component_probs="uniform",
            use_crowding_modes_as_component_centers=True,
        ),
    ),
    "gaussian20mode": ExperimentConfig(
        name="gaussian20mode",
        target=TargetConfig(
            name="gaussian20mode",
            dim=2,
            function_name="Gaussian_20mode",
            modes=GAUSSIAN_20MODE_CENTERS,
            initial_cov_scale=1.0,
            initial_samples_per_mode=100,
            burn_in=10000,
            burnin_and_initial=12000,
            mode_weights=tuple([1.0 / len(GAUSSIAN_20MODE_CENTERS)] * len(GAUSSIAN_20MODE_CENTERS)),
        ),
        run=RunConfig(seed=701),
        random_walk=RandomWalkConfig(stepsize=0.13),
        proposal=ProposalDensityConfig(kde_bandwidth=0.10),
        vae=VAEConfig(
            model="gmm",
            latent_dim=12,
            hidden_dim=128,
            epochs=15,
            num_flows=0,
            n_components=20,
            assignment_weight=0.2,
            assignment_mode="hard",
            balanced_components=True,
            component_probs="uniform",
            use_crowding_modes_as_component_centers=True,
        ),
    ),
}


HYPERPARAMETER_GUIDE: tuple[dict[str, str], ...] = (
    {
        "group": "target",
        "name": "dim, target density, mode centers",
        "role": "Problem definition, not tuned.",
        "paper_note": "Fixed by the synthetic benchmark.",
    },
    {
        "group": "initialization",
        "name": "initial_cov_scale, initial_samples_per_mode",
        "role": "Initial training set for adaptive proposal.",
        "paper_note": "Held fixed per target; report as initialization protocol.",
    },
    {
        "group": "local MH",
        "name": "stepsize",
        "role": "Random-walk proposal scale.",
        "paper_note": "Tune on short pilot chains to a reasonable local acceptance range, then fix for all compared methods.",
    },
    {
        "group": "adaptation",
        "name": "retrain_steps, samples_per_retrain, training_window",
        "role": "How often the generative proposal is updated and how much recent chain history is used.",
        "paper_note": "Computational budget hyperparameters; keep identical across VAE-proposal variants.",
    },
    {
        "group": "fixed-proposal adaptation",
        "name": "warmup_samples, adaptation_interval",
        "role": "Limits VAE/KDE updates to discarded warm-up before a fixed production kernel is used.",
        "paper_note": "Use 10,000 warm-up transitions and a 1,000-transition update interval in the main comparison; report 5k/10k/20k sensitivity.",
    },
    {
        "group": "proposal density",
        "name": "kde_bandwidth, proposal_pool_size, global_proposal_prob",
        "role": "Controls the KDE approximation q(x) used in the MH correction and the mixture of global/local moves.",
        "paper_note": "Bandwidth should be selected from target scale or a small validation grid; report sensitivity.",
    },
    {
        "group": "diffusion proposal density",
        "name": "bins",
        "role": "Histogram resolution for the diffusion proposal density estimate q(x).",
        "paper_note": "Use a pre-specified dimension-aware rule, e.g. bins='auto', and keep the rule fixed across targets; report a small sensitivity grid if challenged.",
    },
    {
        "group": "VAE",
        "name": "model, latent_dim, hidden_dim, epochs",
        "role": "Capacity and training budget of the learned proposal.",
        "paper_note": "Use the same training budget when comparing VAE variants; model type is an ablation factor.",
    },
    {
        "group": "VAE",
        "name": "decoder_likelihood, decoder_df, decoder_scale",
        "role": "Reconstruction distribution used by the VAE decoder; Student-t decoder can be used for heavy-tailed targets.",
        "paper_note": "Use Gaussian decoder for light-tailed Gaussian targets and Student-t decoder for heavy-tailed Student benchmarks; report df/scale as fixed target-family settings.",
    },
    {
        "group": "VAE objective",
        "name": "objective, iwae_samples",
        "role": "Training objective for standard/flow VAE proposal models; IWAE uses multiple latent samples to optimize a tighter importance-weighted bound.",
        "paper_note": "Keep ELBO as the default objective and report IWAE as an ablation when used; GMM-VAE experiments use the ELBO objective.",
    },
    {
        "group": "flow VAE",
        "name": "flow_type, num_flows",
        "role": "Posterior-family flexibility for q(z|x).",
        "paper_note": "Ablation factor; not a prior flow and not used to transform prior samples at generation time.",
    },
    {
        "group": "GMM-VAE",
        "name": "n_components, assignment_mode, assignment_weight, component_probs, optional posterior flows",
        "role": "Component structure used to preserve multiple modes in the proposal.",
        "paper_note": "n_components is set from the estimated mode count; labels may be pseudo-labels from the estimated mode centers or soft assignments. Posterior flows can be included as an ablation for q(z|x,c), but generation still samples from the GMM prior directly.",
    },
)


def get_experiment_config(name: str) -> ExperimentConfig:
    key = name.lower()
    if key not in EXPERIMENTS:
        available = ", ".join(sorted(EXPERIMENTS))
        raise ValueError(f"Unknown experiment '{name}'. Available experiments: {available}")
    return EXPERIMENTS[key]


def target_function(config: ExperimentConfig) -> Callable:
    function = TARGET_FUNCTIONS[config.target.function_name]
    if config.target.function_name == "Gaussian_20mode":
        return function

    # Gaussian_2D, T_Student_2D, and Gaussian_10D historically defaulted to a
    # positive density floor.  A constant floor on R^d is not integrable, so
    # samplers must evaluate the unfloored target and handle underflow in log
    # acceptance ratios instead.
    return lambda theta: function(theta, threshold=0)


def mode_array(config: ExperimentConfig) -> np.ndarray:
    return np.asarray(config.target.modes, dtype=float)


def config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    return asdict(config)


def hyperparameter_guide() -> tuple[dict[str, str], ...]:
    return HYPERPARAMETER_GUIDE

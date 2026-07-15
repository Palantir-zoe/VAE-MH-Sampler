"""Fixed VAE-MH sampler with warm-up-only adaptation.

The sampler may update the VAE and its KDE proposal only during warm-up. The
last proposal pool and KDE are then fixed, and every retained draw is produced
by one fixed mixture of an independent global MH kernel and a local random-walk
MH kernel.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.neighbors import KernelDensity

from src.algorithms.adaptive_vae_mh_sampler import AdaptiveVAE_MH


class FixedVAE_MH(AdaptiveVAE_MH):
    """Fixed VAE-MH with adaptation confined to a discarded warm-up phase."""

    def __init__(
        self,
        *args,
        nsamples: int = 100_000,
        warmup_samples: int = 10_000,
        adaptation_interval: int = 1_000,
        **kwargs,
    ):
        if nsamples < 1:
            raise ValueError("nsamples must be at least 1")
        if warmup_samples < 1:
            raise ValueError("warmup_samples must be at least 1")
        if adaptation_interval < 1:
            raise ValueError("adaptation_interval must be at least 1")

        # The parent class owns the VAE construction/training/generation helpers.
        # Its adaptive run() method is intentionally not used here.
        super().__init__(*args, **kwargs)
        if not 0.0 <= self.global_proposal_prob <= 1.0:
            raise ValueError("global_proposal_prob must lie in [0, 1]")
        if self.kde_bandwidth <= 0.0:
            raise ValueError("kde_bandwidth must be positive")
        if self.proposal_pool_size < 1:
            raise ValueError("proposal_pool_size must be at least 1")
        if self.training_window < 1:
            raise ValueError("training_window must be at least 1")
        self.nsamples = int(nsamples)
        self.warmup_samples = int(warmup_samples)
        self.adaptation_interval = int(adaptation_interval)

        self.production_start_index: int | None = None
        self.retained_samples: np.ndarray | None = None
        self.final_proposal_samples: np.ndarray | None = None
        self.proposal_update_count = 0
        self.phase_times: dict[str, float] = {}

    def _log_target(self, theta: np.ndarray) -> float:
        density = np.asarray(self.target_pdf(theta), dtype=float)
        if density.size != 1:
            raise ValueError("target_pdf must return one scalar density for one state")
        value = float(density.reshape(-1)[0])
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"target_pdf returned an invalid density: {value}")
        if value == 0.0:
            return -np.inf
        return float(np.log(value))

    @staticmethod
    def _log_target_ratio(log_new: float, log_old: float) -> float:
        if np.isneginf(log_new):
            return -np.inf
        if np.isneginf(log_old):
            return np.inf
        return log_new - log_old

    def _transition_block(
        self,
        theta: np.ndarray,
        proposal_samples: np.ndarray,
        kde: KernelDensity,
        n_steps: int,
        cached_log_q: float | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, int | float], float | None]:
        states: list[np.ndarray] = []
        global_attempts = 0
        global_accepts = 0
        local_attempts = 0
        local_accepts = 0
        log_p_theta = self._log_target(theta)

        for _ in range(n_steps):
            if self.rng.random() < self.global_proposal_prob:
                global_attempts += 1
                center_idx = self.rng.integers(len(proposal_samples))
                theta_prime = proposal_samples[center_idx] + self.rng.normal(
                    0.0, self.kde_bandwidth, size=self.dim
                )
                if cached_log_q is None:
                    cached_log_q = float(kde.score_samples(theta.reshape(1, -1))[0])
                log_q_theta = cached_log_q
                log_q_prime = float(kde.score_samples(theta_prime.reshape(1, -1))[0])
                log_p_prime = self._log_target(theta_prime)
                log_alpha = min(
                    0.0,
                    self._log_target_ratio(log_p_prime, log_p_theta) + log_q_theta - log_q_prime,
                )
                if np.log(self.rng.random()) < log_alpha:
                    theta = theta_prime
                    log_p_theta = log_p_prime
                    cached_log_q = log_q_prime
                    global_accepts += 1
            else:
                local_attempts += 1
                theta_prime = theta + self.rng.normal(0.0, self.stepsize_pureMH, size=self.dim)
                log_p_prime = self._log_target(theta_prime)
                log_alpha = min(0.0, self._log_target_ratio(log_p_prime, log_p_theta))
                if np.log(self.rng.random()) < log_alpha:
                    theta = theta_prime
                    log_p_theta = log_p_prime
                    cached_log_q = None
                    local_accepts += 1

            states.append(theta.copy())

        stats: dict[str, int | float] = {
            "vae_attempts": global_attempts,
            "vae_accepts": global_accepts,
            "vae_acceptance": global_accepts / max(global_attempts, 1),
            "mh_attempts": local_attempts,
            "mh_accepts": local_accepts,
            "mh_acceptance": local_accepts / max(local_attempts, 1),
        }
        return theta, states, stats, cached_log_q

    def _training_data(self, initial: np.ndarray, warmup_states: list[np.ndarray]) -> np.ndarray:
        if warmup_states:
            history = np.vstack((initial, np.asarray(warmup_states)))
        else:
            history = initial.copy()
        if len(history) > self.training_window:
            history = history[-self.training_window :]
        history = history.copy()
        self.rng.shuffle(history)
        return history

    def _fit_proposal(self, model, train_data: np.ndarray, epochs: int) -> tuple[np.ndarray, KernelDensity]:
        self._train_model(model, train_data, epochs=epochs)
        proposal_samples = np.asarray(self._generate_model_samples(model), dtype=float)
        if proposal_samples.ndim != 2 or proposal_samples.shape[1] != self.dim:
            raise ValueError(
                f"VAE generated proposal pool with shape {proposal_samples.shape}; expected (*, {self.dim})"
            )
        if len(proposal_samples) < 1 or not np.all(np.isfinite(proposal_samples)):
            raise ValueError("VAE generated an empty or non-finite proposal pool")
        kde = KernelDensity(kernel="gaussian", bandwidth=self.kde_bandwidth).fit(proposal_samples)
        self.proposal_update_count += 1
        return proposal_samples, kde

    def run(self) -> np.ndarray:
        """Run adaptive warm-up followed by a fixed-kernel production chain."""
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.diagnostics = []
        self.proposal_update_count = 0
        self.phase_times = {}
        self.production_start_index = None
        self.retained_samples = None
        self.final_proposal_samples = None
        total_start = time.perf_counter()
        initial = np.asarray(self.initial_samples, dtype=float).copy()
        if initial.ndim != 2 or initial.shape[1] != self.dim or len(initial) < 1:
            raise ValueError(f"initial_samples must have shape (n, {self.dim}) with n >= 1")
        if not np.all(np.isfinite(initial)):
            raise ValueError("initial_samples must contain only finite values")

        print(
            f"Fixed VAE-MH started | model={self.vae_model} | warmup={self.warmup_samples} | "
            f"production={self.nsamples} | interval={self.adaptation_interval}"
        )
        model = self._build_model().to(self.device)
        theta = initial[self.rng.integers(len(initial))].copy()
        warmup_states: list[np.ndarray] = []

        warmup_start = time.perf_counter()
        train_data = self._training_data(initial, warmup_states)
        proposal_samples, kde = self._fit_proposal(model, train_data, epochs=self.epochs)

        completed = 0
        block_index = 0
        while completed < self.warmup_samples:
            block_index += 1
            block_start = time.perf_counter()
            block_size = min(self.adaptation_interval, self.warmup_samples - completed)
            theta, block_states, stats, _ = self._transition_block(
                theta, proposal_samples, kde, block_size
            )
            warmup_states.extend(block_states)
            completed += block_size

            train_data = self._training_data(initial, warmup_states)
            retrain_epochs = self.epochs if block_index <= 20 else max(1, int(0.75 * self.epochs))
            proposal_samples, kde = self._fit_proposal(model, train_data, epochs=retrain_epochs)
            elapsed = time.perf_counter() - block_start
            diagnostic = {
                "phase": "warmup",
                "iteration": block_index,
                "phase_samples": completed,
                "block_samples": block_size,
                "training_samples": len(train_data),
                "proposal_pool_size": len(proposal_samples),
                "proposal_fixed": False,
                "iteration_time": elapsed,
                **stats,
            }
            self.diagnostics.append(diagnostic)
            print(
                f"Warm-up {completed}/{self.warmup_samples} | global acc={stats['vae_acceptance']:.3f} | "
                f"local acc={stats['mh_acceptance']:.3f} | train={len(train_data)} | {elapsed:.1f}s"
            )

        self.phase_times["warmup_seconds"] = time.perf_counter() - warmup_start

        # No model training, proposal generation, or KDE fitting occurs below this line.
        self.final_proposal_samples = proposal_samples.copy()
        fixed_kde = kde
        self.production_start_index = len(warmup_states)

        production_start = time.perf_counter()
        production_states: list[np.ndarray] = []
        cached_log_q = None
        completed = 0
        production_block = 0
        while completed < self.nsamples:
            production_block += 1
            block_start = time.perf_counter()
            block_size = min(self.adaptation_interval, self.nsamples - completed)
            theta, block_states, stats, cached_log_q = self._transition_block(
                theta,
                self.final_proposal_samples,
                fixed_kde,
                block_size,
                cached_log_q=cached_log_q,
            )
            production_states.extend(block_states)
            completed += block_size
            elapsed = time.perf_counter() - block_start
            self.diagnostics.append(
                {
                    "phase": "production",
                    "iteration": production_block,
                    "phase_samples": completed,
                    "block_samples": block_size,
                    "training_samples": 0,
                    "proposal_pool_size": len(self.final_proposal_samples),
                    "proposal_fixed": True,
                    "iteration_time": elapsed,
                    **stats,
                }
            )
            if production_block == 1 or completed == self.nsamples or production_block % 10 == 0:
                print(
                    f"Production {completed}/{self.nsamples} | global acc={stats['vae_acceptance']:.3f} | "
                    f"local acc={stats['mh_acceptance']:.3f} | {elapsed:.1f}s"
                )

        self.phase_times["production_seconds"] = time.perf_counter() - production_start
        self.phase_times["total_seconds"] = time.perf_counter() - total_start
        for item in self.diagnostics:
            item["warmup_seconds"] = self.phase_times["warmup_seconds"]
            item["production_seconds"] = self.phase_times["production_seconds"]
            item["total_time"] = self.phase_times["total_seconds"]

        self.retained_samples = np.asarray(production_states, dtype=float)
        # The mode-informed initial cloud is training data, not Markov-chain
        # output, so it is deliberately not prepended to the saved chain.
        full_chain = np.vstack((np.asarray(warmup_states), self.retained_samples))
        print(
            f"Fixed VAE-MH complete | warm-up={self.phase_times['warmup_seconds']:.1f}s | "
            f"production={self.phase_times['production_seconds']:.1f}s | "
            f"proposal updates={self.proposal_update_count}"
        )
        return full_chain

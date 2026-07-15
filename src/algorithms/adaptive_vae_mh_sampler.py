import time
import numpy as np
import torch
from sklearn.neighbors import KernelDensity

from src.utils import train_gmm_vae, train_standard_vae, train_vae_flows
from src.VAEs.gmm_vae import GMMVAE
from src.VAEs.standard_VAE import VAE
from src.VAEs.VAE_flows import VAE_Flow


class AdaptiveVAE_MH:
    def __init__(
        self,
        target_pdf,
        initial_samples,
        dim,
        latent_dim,
        *,
        stepsize_pureMH,
        epochs,
        kde_bandwidth,
        hidden_dim,
        vae_model,
        seed,
        flow_type=None,
        num_flows=0,
        retrain_steps=100,
        samples_per_retrain=1000,
        training_window=3000,
        n_components=None,
        component_centers=None,
        assignment_weight=0.0,
        assignment_mode="soft",
        proposal_pool_size=10000,
        balanced_components=True,
        component_probs="learned",
        global_proposal_prob=0.85,
        decoder_likelihood="gaussian",
        decoder_df=5.0,
        decoder_scale=1.0,
        vae_objective="elbo",
        iwae_samples=5,
    ):
        self.target_pdf = target_pdf
        self.initial_samples = initial_samples
        self.dim = dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.retrain_steps = retrain_steps
        self.samples_per_retrain = samples_per_retrain
        self.stepsize_pureMH = stepsize_pureMH
        self.training_window = training_window
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.kde_bandwidth = kde_bandwidth
        self.flow_type = flow_type
        self.num_flows = num_flows
        self.vae_model = vae_model.lower()
        self.n_components = n_components
        self.component_centers = component_centers
        self.assignment_weight = assignment_weight
        self.assignment_mode = assignment_mode
        self.proposal_pool_size = proposal_pool_size
        self.balanced_components = balanced_components
        self.component_probs = component_probs
        self.global_proposal_prob = global_proposal_prob
        self.decoder_likelihood = decoder_likelihood
        self.decoder_df = decoder_df
        self.decoder_scale = decoder_scale
        self.vae_objective = str(vae_objective).replace("-", "_").lower()
        self.iwae_samples = iwae_samples
        self.diagnostics = []

        if self.vae_objective not in {"elbo", "iwae"}:
            raise ValueError("vae_objective must be one of: elbo, iwae")
        if self.vae_model in {"gmm", "gmm_vae", "gmm-vae", "component"} and self.vae_objective != "elbo":
            raise ValueError("IWAE objective is currently implemented only for standard and flow VAEs, not GMM-VAE.")

        self.device = torch.device("cpu")

    def _build_model(self):
        if self.vae_model in {"flow", "vae_flow", "vae-flows"}:
            return VAE_Flow(
                input_dim=self.dim,
                latent_dim=self.latent_dim,
                flow_type=self.flow_type,
                num_flows=self.num_flows,
                hidden_dim=self.hidden_dim,
                decoder_likelihood=self.decoder_likelihood,
                decoder_df=self.decoder_df,
                decoder_scale=self.decoder_scale,
            )
        if self.vae_model in {"standard", "standard_vae", "vae"}:
            return VAE(
                input_dim=self.dim,
                latent_dim=self.latent_dim,
                hidden_dim=self.hidden_dim,
                decoder_likelihood=self.decoder_likelihood,
                decoder_df=self.decoder_df,
                decoder_scale=self.decoder_scale,
            )
        if self.vae_model in {"gmm", "gmm_vae", "gmm-vae", "component"}:
            if self.n_components is None:
                if self.component_centers is None:
                    raise ValueError("n_components or component_centers must be provided when vae_model='gmm'.")
                self.n_components = len(self.component_centers)
            return GMMVAE(
                input_dim=self.dim,
                latent_dim=self.latent_dim,
                n_components=self.n_components,
                hidden_dim=self.hidden_dim,
                component_centers=self.component_centers,
                flow_type=self.flow_type,
                num_flows=self.num_flows,
                decoder_likelihood=self.decoder_likelihood,
                decoder_df=self.decoder_df,
                decoder_scale=self.decoder_scale,
            )
        raise ValueError(f"Unknown vae_model: {self.vae_model}")

    def _train_model(self, model, train_data, epochs):
        if self.vae_model in {"flow", "vae_flow", "vae-flows"}:
            train_vae_flows(
                model,
                train_data,
                epochs=epochs,
                objective=self.vae_objective,
                iwae_samples=self.iwae_samples,
            )
        elif self.vae_model in {"standard", "standard_vae", "vae"}:
            train_standard_vae(
                model,
                train_data,
                epochs=epochs,
                objective=self.vae_objective,
                iwae_samples=self.iwae_samples,
            )
        elif self.vae_model in {"gmm", "gmm_vae", "gmm-vae", "component"}:
            train_gmm_vae(
                model,
                train_data,
                epochs=epochs,
                component_centers=self.component_centers,
                assignment_weight=self.assignment_weight,
                assignment_mode=self.assignment_mode,
            )
        else:
            raise ValueError(f"Unknown vae_model: {self.vae_model}")

    def _generate_model_samples(self, model):
        if self.vae_model in {"gmm", "gmm_vae", "gmm-vae", "component"}:
            return model.generate(
                self.proposal_pool_size,
                balanced=self.balanced_components,
                component_probs=self.component_probs,
            )
        return model.generate(self.proposal_pool_size)

    def run(self):
        torch.manual_seed(self.seed)
        print(
            f"Adaptive VAE-MH chain started | model={self.vae_model} | "
            f"objective={self.vae_objective} | device={self.device} | "
            f"training_window={self.training_window} samples"
        )

        model = self._build_model()
        model.to(self.device)

        print("Initializing VAE samples pool...")
        vae_samples = self.initial_samples.copy()

        samples = self.initial_samples.copy()
        theta = samples[self.rng.integers(samples.shape[0])].copy()

        accepted_vae = []
        accepted_mh = []
        vae_rates = []
        total_time = 0.0

        for iteration in range(self.retrain_steps):
            start_time = time.time()

            kde = KernelDensity(kernel="gaussian", bandwidth=self.kde_bandwidth).fit(vae_samples)

            accept_vae = 0
            attempt_vae = 0
            accept_mh = 0
            attempt_mh = 0

            for i in range(self.samples_per_retrain):
                if self.rng.random() < self.global_proposal_prob:
                    # ================= VAE global proposal =================
                    attempt_vae += 1

                    # KDE continuous sampling
                    center_idx = self.rng.integers(len(vae_samples))
                    theta_prime = vae_samples[center_idx] + self.rng.normal(0, self.kde_bandwidth, size=self.dim)

                    # Proposal ratio log[q(theta) / q(theta_prime)].
                    log_q_theta = kde.score_samples(theta.reshape(1, -1))[0]
                    log_q_theta_prime = kde.score_samples(theta_prime.reshape(1, -1))[0]

                    # Target ratio. The floor only guards against numerical underflow.
                    p_theta = max(self.target_pdf(theta), 1e-300)
                    p_theta_prime = max(self.target_pdf(theta_prime), 1e-300)
                    target_ratio = p_theta_prime / p_theta
                    proposal_ratio = np.exp(log_q_theta - log_q_theta_prime)

                    # MH acceptance probability:
                    # min(1, [pi(theta_prime) / pi(theta)] * [q(theta) / q(theta_prime)]).
                    alpha = min(1.0, target_ratio * proposal_ratio)

                    if self.rng.random() < alpha:
                        theta = theta_prime.copy()
                        accept_vae += 1
                        accepted_vae.append(theta.copy())

                else:
                    # ================= Random Walk MH =================
                    attempt_mh += 1
                    theta_prime = theta + self.rng.normal(0, self.stepsize_pureMH, size=self.dim)

                    # Target ratio. The floor only guards against numerical underflow.
                    p_theta = max(self.target_pdf(theta), 1e-300)
                    p_theta_prime = max(self.target_pdf(theta_prime), 1e-300)
                    p_ratio = p_theta_prime / p_theta

                    if self.rng.random() < min(1.0, p_ratio):
                        theta = theta_prime.copy()
                        accept_mh += 1
                        accepted_mh.append(theta.copy())

                samples = np.vstack([samples, theta])

            # ================= retrain =================
            if len(samples) > self.training_window:
                train_data = samples[-self.training_window :].copy()
            else:
                train_data = samples.copy()

            self.rng.shuffle(train_data)
            retrain_epochs = self.epochs if iteration < 20 else max(1, int(0.75 * self.epochs))

            print(f"Retraining {self.vae_model} with {len(train_data)} samples...")
            self._train_model(model, train_data, epochs=retrain_epochs)
            vae_samples = self._generate_model_samples(model)

            end_time = time.time()
            iteration_time = end_time - start_time
            total_time += iteration_time

            vae_rate = accept_vae / max(attempt_vae, 1)
            mh_rate = accept_mh / max(attempt_mh, 1)
            vae_rates.append(vae_rate)
            self.diagnostics.append(
                {
                    "iteration": iteration + 1,
                    "vae_acceptance": vae_rate,
                    "mh_acceptance": mh_rate,
                    "vae_attempts": attempt_vae,
                    "mh_attempts": attempt_mh,
                    "training_samples": len(train_data),
                    "iteration_time": iteration_time,
                    "total_time": total_time,
                }
            )

            print(
                f"Iter {iteration + 1}/{self.retrain_steps} | "
                f"VAE acc: {vae_rate:.3f} | "
                f"MH acc: {mh_rate:.3f} | "
                f"Training samples: {len(train_data)} | "
                f"Time: {iteration_time:.1f}s | "
                f"Total: {total_time:.1f}s"
            )

        return samples

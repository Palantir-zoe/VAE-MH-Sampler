"""
Diffusion-MH comparison baseline.

This module adapts the diffusion-proposal MH idea and code accompanying
Hunt-Smith et al. (2024), "Accelerating Markov Chain Monte Carlo sampling with
diffusion models":

    https://github.com/NickHunt-Smith/MCMC-diffusion
    https://doi.org/10.1016/j.cpc.2023.109059

The upstream repository did not show an explicit license file when this notice
was prepared. See THIRD_PARTY_NOTICES.md before redistributing this baseline.
"""

import time

import numpy as np

from src import diffusion


class Diffusion_MH:
    def __init__(
        self,
        target,
        nsamples,
        dim,
        stepsize_pureMH,
        initial_samples,
        *,
        seed,
        retrains=100,
        samples_per_retrain=1000,
        nsteps=20,
        bins="auto",
        noise_width=0.05,
        beta_1=0.1,
        beta_2=0.3,
        training_window=3000,
        proposal_pool_size=10000,
        global_proposal_prob=0.85,
    ):
        self.target = target
        self.dim = dim
        self.initial_samples = initial_samples
        self.retrains = retrains
        self.samples_per_retrain = samples_per_retrain
        self.nsteps = nsteps
        self.stepsize_pureMH = stepsize_pureMH
        self.bins = bins
        self.noise_width = noise_width
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.nsamples = nsamples
        self.rng = np.random.default_rng(seed)
        self.diffusion_rng = np.random.default_rng(seed + 1_000_000)
        self.training_window = training_window
        self.proposal_pool_size = proposal_pool_size
        self.global_proposal_prob = global_proposal_prob
        self.diagnostics = []

    def _resolved_bins(self, proposal_samples):
        if isinstance(self.bins, str):
            bins = self.bins.lower()
            if bins == "auto":
                # Dimension-aware fixed rule: enough bins to show structure, but not so many
                # that the product of marginal histograms is mostly empty in higher dimension.
                return int(np.clip(np.sqrt(len(proposal_samples) / max(self.dim, 1)), 10, 50))
            return bins
        return int(self.bins)

    def _bin_index(self, value, edges):
        return int(np.clip(np.searchsorted(edges, value, side="right") - 1, 0, len(edges) - 2))

    def _histogram_proposal(self, proposal_samples):
        resolved_bins = self._resolved_bins(proposal_samples)
        histograms = []
        edges = []
        for dim_iter in range(self.dim):
            counts, dim_edges = np.histogram(proposal_samples[:, dim_iter], bins=resolved_bins)
            probs = counts / max(np.sum(counts), 1)
            histograms.append(probs)
            edges.append(dim_edges)
        return histograms, edges, resolved_bins

    def _proposal_log_mass(self, theta, histograms, edges):
        log_q = 0.0
        for dim_iter in range(self.dim):
            edge_loc = self._bin_index(theta[dim_iter], edges[dim_iter])
            log_q += np.log(max(histograms[dim_iter][edge_loc], 1e-300))
        return log_q

    def run(self):
        print("Diffusion MCMC chain started")
        training_samples = self.initial_samples
        initial_sample_size = len(training_samples)
        desired_sample_size = self.proposal_pool_size
        var_guess = []
        for _ in range(0, self.nsteps):
            var_guess.append(1)
        var_guess = np.array(var_guess)

        # Train diffusion model on initial seeded samples
        model = diffusion.DiffusionModel(
            self.dim,
            self.nsteps,
            self.noise_width,
            initial_sample_size,
            desired_sample_size,
            training_samples,
            var_guess,
            self.beta_1,
            self.beta_2,
            rng=self.diffusion_rng,
        )
        diffusion_samples, vars = model.fit()

        samples_final = self.initial_samples
        theta = samples_final[self.rng.integers(0, len(samples_final))]
        accepted_diffusion = []
        accepted_MH = []
        total_time = 0
        diffusion_rate = []

        for retrain_iter in range(self.retrains):

            start = time.time()

            H, edges, resolved_bins = self._histogram_proposal(diffusion_samples)

            naccepted_diffusion = 0
            nattempted_diffusion = 0
            naccepted = 0
            nattempted = 0
            for i in range(self.samples_per_retrain):
                rand = self.rng.uniform()
                # Diffusion as proposal some of the time
                if rand < self.global_proposal_prob:
                    nattempted_diffusion += 1
                    rand_pick = self.rng.integers(len(diffusion_samples))
                    theta_prime = diffusion_samples[rand_pick]

                    log_q_prime = self._proposal_log_mass(theta_prime, H, edges)
                    log_q = self._proposal_log_mass(theta, H, edges)

                    log_target_prime = np.log(max(self.target(theta_prime), 1e-300))
                    log_target = np.log(max(self.target(theta), 1e-300))
                    log_accept = log_target_prime - log_target + log_q - log_q_prime
                    a = min(1, np.exp(min(log_accept, 0.0)))
                    u = self.rng.uniform()
                    if u < a:
                        naccepted_diffusion += 1
                        theta = theta_prime
                        accepted_diffusion.append(theta_prime.copy())
                # M-H the rest of the time
                else:
                    nattempted += 1
                    theta_prime = theta + self.rng.normal(0, self.stepsize_pureMH, self.dim)

                    a = min(1, self.target(theta_prime) / self.target(theta))
                    u = self.rng.uniform()
                    if u < a:
                        naccepted += 1
                        theta = theta_prime
                        accepted_MH.append(theta_prime.copy())
                samples_final = np.vstack((samples_final, theta))


            if len(samples_final) > self.training_window:
                training_samples = samples_final[-self.training_window:]
            else:
                training_samples = samples_final


            initial_sample_size = len(training_samples)
            desired_sample_size = self.proposal_pool_size

            # Retrain Diffusion with consistent sample sizes
            var_guess = vars
            model = diffusion.DiffusionModel(
                self.dim,
                self.nsteps,
                self.noise_width,
                initial_sample_size,
                desired_sample_size,
                training_samples,
                var_guess,
                self.beta_1,
                self.beta_2,
                rng=self.diffusion_rng,
            )
            diffusion_samples, vars = model.fit()
            end = time.time()

            total_time += end - start
            diffusion_acceptance = naccepted_diffusion / max(nattempted_diffusion, 1)
            mh_acceptance = naccepted / max(nattempted, 1)
            self.diagnostics.append(
                {
                    "iteration": retrain_iter + 1,
                    "diffusion_acceptance": diffusion_acceptance,
                    "global_acceptance": diffusion_acceptance,
                    "mh_acceptance": mh_acceptance,
                    "diffusion_attempts": nattempted_diffusion,
                    "global_attempts": nattempted_diffusion,
                    "mh_attempts": nattempted,
                    "training_samples": len(training_samples),
                    "proposal_pool_size": len(diffusion_samples),
                    "histogram_bins": resolved_bins,
                    "iteration_time": end - start,
                    "total_time": total_time,
                }
            )
            print(
                "Number of retrains = "
                + str(retrain_iter + 1)
                + "/"
                + str(self.retrains)
                + "\n"
                + "Diffusion acceptance efficiency = "
                + str(diffusion_acceptance)
                + "\n"
                + "Metropolis acceptance efficiency = "
                + str(mh_acceptance)
                + "\n"
                + "Training samples used = "
                + str(len(training_samples))
                + "\n"
                + "Histogram bins = "
                + str(resolved_bins)
                + "\n"
                + "Previous Retrain Time = "
                + str(np.round(end - start))
                + " seconds "
                + "\n"
                + "Total Retrain Time = "
                + str(np.round(total_time))
                + " seconds "
            )
            diffusion_rate.append(diffusion_acceptance)
        return samples_final

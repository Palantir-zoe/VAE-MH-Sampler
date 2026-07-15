import unittest

import numpy as np
from sklearn.neighbors import KernelDensity

from src.algorithms.fixed_vae_mh_sampler import FixedVAE_MH
from src.experiment_config import target_function
from src.experiment_runner import load_config


class _DummyModel:
    def to(self, _device):
        return self


class _FastFixedSampler(FixedVAE_MH):
    def _build_model(self):
        return _DummyModel()

    def _fit_proposal(self, model, train_data, epochs):
        del model, train_data, epochs
        pool = self.rng.normal(size=(64, self.dim))
        kde = KernelDensity(kernel="gaussian", bandwidth=self.kde_bandwidth).fit(pool)
        self.proposal_update_count += 1
        return pool, kde


class FixedVAEMHTests(unittest.TestCase):
    def test_only_production_draws_are_retained_and_proposal_is_fixed(self):
        rng = np.random.default_rng(9)
        initial = rng.normal(size=(20, 2))
        sampler = _FastFixedSampler(
            target_pdf=lambda x: np.exp(-0.5 * np.dot(x, x)),
            initial_samples=initial,
            dim=2,
            latent_dim=2,
            stepsize_pureMH=1.0,
            epochs=1,
            hidden_dim=8,
            vae_model="standard",
            retrain_steps=0,
            samples_per_retrain=10,
            training_window=30,
            kde_bandwidth=0.8,
            proposal_pool_size=64,
            global_proposal_prob=0.6,
            nsamples=80,
            warmup_samples=20,
            adaptation_interval=10,
            seed=17,
        )

        chain = sampler.run()

        self.assertEqual(chain.shape, (100, 2))
        self.assertEqual(sampler.production_start_index, 20)
        self.assertEqual(sampler.retained_samples.shape, (80, 2))
        np.testing.assert_allclose(sampler.retained_samples, chain[20:])
        self.assertEqual(sampler.proposal_update_count, 3)  # initial fit + two warm-up updates

        production_diagnostics = [d for d in sampler.diagnostics if d["phase"] == "production"]
        self.assertEqual(sum(d["block_samples"] for d in production_diagnostics), 80)
        self.assertTrue(all(d["proposal_fixed"] for d in production_diagnostics))
        self.assertTrue(all(d["training_samples"] == 0 for d in production_diagnostics))

    def test_experiment_target_is_not_density_floored(self):
        config = load_config("gaussian2d")
        density = target_function(config)(np.array([1000.0, 0.0]))
        self.assertEqual(float(density), 0.0)


if __name__ == "__main__":
    unittest.main()

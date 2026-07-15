import unittest

from src.experiment_runner import load_config


PAPER_CONFIGS = {
    "gaussian2d": {
        "seed": 901,
        "h": 0.8,
        "rw": 1.2,
        "components": 2,
        "latent": 4,
        "hidden": 128,
        "epochs": 15,
        "decoder": "gaussian",
        "decoder_df": 5.0,
        "decoder_scale": 1.0,
        "assignment_weight": 0.0,
    },
    "t2d": {
        "seed": 1001,
        "h": 0.8,
        "rw": 1.2,
        "components": 2,
        "latent": 4,
        "hidden": 128,
        "epochs": 15,
        "decoder": "student_t",
        "decoder_df": 5.0,
        "decoder_scale": 0.8,
        "assignment_weight": 0.0,
    },
    "gaussian10d": {
        "seed": 801,
        "h": 1.0,
        "rw": 0.48,
        "components": 2,
        "latent": 4,
        "hidden": 64,
        "epochs": 20,
        "decoder": "gaussian",
        "decoder_df": 5.0,
        "decoder_scale": 1.0,
        "assignment_weight": 0.2,
    },
    "gaussian20mode": {
        "seed": 701,
        "h": 0.1,
        "rw": 0.13,
        "components": 20,
        "latent": 12,
        "hidden": 128,
        "epochs": 15,
        "decoder": "gaussian",
        "decoder_df": 5.0,
        "decoder_scale": 1.0,
        "assignment_weight": 0.2,
    },
}


class PaperExperimentConfigTests(unittest.TestCase):
    def test_canonical_configs_match_paper(self):
        for name, expected in PAPER_CONFIGS.items():
            with self.subTest(target=name):
                config = load_config(name)
                self.assertEqual(config.run.seed, expected["seed"])
                self.assertEqual(config.run.nsamples, 100000)
                self.assertEqual(config.run.retrain_steps, 100)
                self.assertEqual(config.run.samples_per_retrain, 1000)
                self.assertEqual(config.run.training_window, 3000)
                self.assertEqual(config.run.warmup_samples, 10000)
                self.assertEqual(config.run.adaptation_interval, 1000)
                self.assertEqual(config.target.initial_samples_per_mode, 100)
                self.assertEqual(config.proposal.kde_bandwidth, expected["h"])
                self.assertEqual(config.proposal.global_proposal_prob, 0.85)
                self.assertEqual(config.proposal.proposal_pool_size, 10000)
                self.assertEqual(config.random_walk.stepsize, expected["rw"])
                self.assertEqual(config.vae.model, "gmm")
                self.assertEqual(config.vae.n_components, expected["components"])
                self.assertEqual(config.vae.latent_dim, expected["latent"])
                self.assertEqual(config.vae.hidden_dim, expected["hidden"])
                self.assertEqual(config.vae.epochs, expected["epochs"])
                self.assertEqual(config.vae.num_flows, 0)
                self.assertIsNone(config.vae.flow_type)
                self.assertEqual(config.vae.decoder_likelihood, expected["decoder"])
                self.assertEqual(config.vae.decoder_df, expected["decoder_df"])
                self.assertEqual(config.vae.decoder_scale, expected["decoder_scale"])
                self.assertEqual(config.vae.assignment_weight, expected["assignment_weight"])
                self.assertEqual(config.vae.assignment_mode, "hard")
                self.assertTrue(config.vae.balanced_components)
                self.assertEqual(config.vae.component_probs, "uniform")
                self.assertTrue(config.vae.use_crowding_modes_as_component_centers)

    def test_non_gmm_override_clears_gmm_only_settings(self):
        standard = load_config("gaussian10d", vae_model="standard")
        self.assertEqual(standard.vae.num_flows, 0)
        self.assertIsNone(standard.vae.flow_type)
        self.assertIsNone(standard.vae.n_components)
        self.assertEqual(standard.vae.assignment_weight, 0.0)
        self.assertEqual(standard.vae.assignment_mode, "soft")
        self.assertFalse(standard.vae.balanced_components)
        self.assertFalse(standard.vae.use_crowding_modes_as_component_centers)

        flow = load_config("gaussian10d", vae_model="flow")
        self.assertEqual(flow.vae.num_flows, 2)
        self.assertEqual(flow.vae.flow_type, "NeuralSpline")
        self.assertIsNone(flow.vae.n_components)
        self.assertEqual(flow.vae.assignment_weight, 0.0)
        self.assertEqual(flow.vae.assignment_mode, "soft")
        self.assertFalse(flow.vae.balanced_components)
        self.assertFalse(flow.vae.use_crowding_modes_as_component_centers)


if __name__ == "__main__":
    unittest.main()

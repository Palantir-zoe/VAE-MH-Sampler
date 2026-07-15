import argparse

from _bootstrap import add_project_root

add_project_root()

from src.experiment_config import EXPERIMENTS, hyperparameter_guide
from src.experiment_runner import postprocess_named_experiment, run_named_experiment


def parse_int_or_auto(value: str):
    value = value.strip().lower()
    if value == "auto":
        return value
    return int(value)


def parse_args():
    parser = argparse.ArgumentParser(description="Run configured generative-MCMC experiments.")
    parser.add_argument(
        "--experiment",
        choices=sorted(EXPERIMENTS),
        default="gaussian20mode",
        help="Benchmark target to run.",
    )
    parser.add_argument(
        "--algorithm",
        choices=["adaptive_vae_mh", "fixed_vae_mh", "diffusion_mh", "pure_mh"],
        default="adaptive_vae_mh",
        help="Sampler to run.",
    )
    parser.add_argument(
        "--vae-model",
        choices=["standard", "flow", "gmm"],
        default=None,
        help="Override the configured VAE proposal model for Adaptive or Fixed VAE-MH.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override the VAE training epochs per retrain.")
    parser.add_argument("--flow-type", default=None, help="Override the posterior flow type.")
    parser.add_argument("--num-flows", type=int, default=None, help="Override the number of posterior flow layers.")
    parser.add_argument("--training-window", type=int, default=None, help="Override the number of recent samples used to retrain adaptive proposals.")
    parser.add_argument("--kde-bandwidth", type=float, default=None, help="Override the KDE bandwidth used for q(x) in the MH ratio.")
    parser.add_argument("--global-proposal-prob", type=float, default=None, help="Override the probability of using the learned global proposal.")
    parser.add_argument("--proposal-pool-size", type=int, default=None, help="Override the number of generated global proposal samples.")
    parser.add_argument("--diffusion-bins", type=parse_int_or_auto, default=None, help="Override diffusion histogram bins, e.g. auto, 20, or 50.")
    parser.add_argument("--decoder-likelihood", choices=["gaussian", "student_t"], default=None, help="Override VAE decoder likelihood.")
    parser.add_argument("--decoder-df", type=float, default=None, help="Degrees of freedom for Student-t decoder.")
    parser.add_argument("--decoder-scale", type=float, default=None, help="Fixed scale for Student-t decoder noise.")
    parser.add_argument("--vae-objective", choices=["elbo", "iwae"], default=None, help="Training objective for standard/flow VAE proposal models.")
    parser.add_argument("--iwae-samples", type=int, default=None, help="Number of latent importance samples for the IWAE objective.")
    parser.add_argument(
        "--warmup-samples",
        type=int,
        default=None,
        help="Discarded adaptive draws before fixing the VAE/KDE proposal.",
    )
    parser.add_argument(
        "--adaptation-interval",
        type=int,
        default=None,
        help="Warm-up draws between VAE/KDE updates for Fixed VAE-MH.",
    )
    parser.add_argument("--postprocess-only", action="store_true", help="Regenerate metrics and figures from saved samples without sampling.")
    parser.add_argument("--no-save", action="store_true", help="Run without writing outputs.")
    parser.add_argument("--show-hyperparameters", action="store_true", help="Print the hyperparameter guide and exit.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.show_hyperparameters:
        for item in hyperparameter_guide():
            print(f"[{item['group']}] {item['name']}")
            print(f"  role: {item['role']}")
            print(f"  paper note: {item['paper_note']}")
        return

    run_kwargs = dict(
        algorithm=args.algorithm,
        vae_model=args.vae_model,
        epochs=args.epochs,
        flow_type=args.flow_type,
        num_flows=args.num_flows,
        training_window=args.training_window,
        kde_bandwidth=args.kde_bandwidth,
        global_proposal_prob=args.global_proposal_prob,
        proposal_pool_size=args.proposal_pool_size,
        diffusion_bins=args.diffusion_bins,
        decoder_likelihood=args.decoder_likelihood,
        decoder_df=args.decoder_df,
        decoder_scale=args.decoder_scale,
        vae_objective=args.vae_objective,
        iwae_samples=args.iwae_samples,
        warmup_samples=args.warmup_samples,
        adaptation_interval=args.adaptation_interval,
    )
    if args.postprocess_only:
        result = postprocess_named_experiment(args.experiment, **run_kwargs)
    else:
        result = run_named_experiment(args.experiment, **run_kwargs, save=not args.no_save)

    print("\nExperiment finished" if not args.postprocess_only else "\nPostprocess finished")
    print(f"experiment: {result['config'].name}")
    print(f"algorithm: {result['algorithm']}")
    print(f"samples: {result['samples'].shape}")
    print(f"post-burn-in samples: {result['trimmed_samples'].shape}")
    if result["metrics"]:
        print(f"mean ESS: {result['metrics']['mean_ess']:.2f}")
        print(f"min ESS: {result['metrics']['min_ess']:.2f}")
        if "mode_coverage_nearest" in result["metrics"]:
            print(f"mode coverage: {result['metrics']['mode_coverage_nearest']}")
            print(f"mode TV distance: {result['metrics']['mode_tv_distance_nearest']:.4f}")
            print(f"mode transition rate: {result['metrics']['mode_transition_rate']:.4f}")
    if not args.no_save:
        print("outputs:")
        for path in result["paths"].values():
            print(f"  {path}")


if __name__ == "__main__":
    main()

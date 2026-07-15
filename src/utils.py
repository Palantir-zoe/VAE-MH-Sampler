import json
import os
import sys
from functools import partial

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from src.optimization.mm_cde import MMCDE


def negate_function(func, *args, **kwargs):
    """Return a new function that computes the negative of the original function."""
    partial_func = partial(func, *args, **kwargs)

    def negated(*call_args, **call_kwargs):
        return -partial_func(*call_args, **call_kwargs)

    negated.__name__ = f"negated_{func.__name__}"
    return negated


def lprint(msg):
    sys.stdout.write("\r")
    sys.stdout.write(msg)
    sys.stdout.flush()


def plot_trace_2d(samples, title="2D Trace Plot", figsize=(8, 6), alpha=0.6, linewidth=0.8, color="C0"):
    samples = np.asarray(samples)
    if samples.shape[1] != 2:
        raise ValueError("Input samples must be of shape (N, 2)")

    x = samples[:, 0]
    y = samples[:, 1]

    plt.figure(figsize=figsize)
    plt.plot(x, y, color=color, alpha=alpha, linewidth=linewidth, zorder=1)
    plt.scatter(x, y, c=range(len(x)), cmap="viridis", s=5, zorder=2)  # 鍙€夛細鐢ㄩ鑹茶〃绀烘椂闂?
    plt.colorbar(label="Step Index")
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def _normalize_vae_objective(objective):
    objective = str(objective).replace("-", "_").lower()
    if objective not in {"elbo", "iwae"}:
        raise ValueError("objective must be one of: elbo, iwae")
    return objective


def train_vae_flows(model, data, epochs, objective="elbo", iwae_samples=5):
    objective = _normalize_vae_objective(objective)
    # print(f"Model is on device: {next(model.parameters()).device}")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    data_tensor = torch.tensor(data, dtype=torch.float32).to(next(model.parameters()).device)
    dataset = TensorDataset(data_tensor)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        current_beta = min(1.0, 0.1 + epoch * 0.1)
        for (batch,) in loader:
            optimizer.zero_grad()
            if objective == "iwae":
                loss = model.iwae_loss_function(batch, num_importance_samples=iwae_samples)
            else:
                recon, mu, logvar, z0, z, log_det = model(batch)
                loss = model.loss_function(recon, batch, mu, logvar, log_det, beta=current_beta, z0=z0, z=z)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * batch.size(0)
        objective_note = f"objective: {objective}"
        if objective == "iwae":
            objective_note += f" K: {iwae_samples}"
        else:
            objective_note += f" beta: {current_beta:.2f}"
        print(f"Epoch {epoch + 1}/{epochs} loss: {total_loss / len(dataset):.6f} {objective_note}")


def _nearest_component_labels(data_tensor, component_centers):
    centers = torch.tensor(component_centers, dtype=torch.float32, device=data_tensor.device)
    distances = torch.cdist(data_tensor, centers)
    return torch.argmin(distances, dim=1)


def train_standard_vae(model, data, epochs, objective="elbo", iwae_samples=5):
    objective = _normalize_vae_objective(objective)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    data_tensor = torch.tensor(data, dtype=torch.float32).to(next(model.parameters()).device)
    dataset = TensorDataset(data_tensor)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0.0
        current_beta = min(1.0, 0.1 + epoch * 0.1)
        for (batch,) in loader:
            optimizer.zero_grad()
            if objective == "iwae":
                loss = model.iwae_loss_function(batch, num_importance_samples=iwae_samples)
            else:
                recon, mu, logvar, _ = model(batch)
                loss = model.loss_function(recon, batch, mu, logvar, current_beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * batch.size(0)
        objective_note = f"objective: {objective}"
        if objective == "iwae":
            objective_note += f" K: {iwae_samples}"
        else:
            objective_note += f" beta: {current_beta:.2f}"
        print(f"Epoch {epoch + 1}/{epochs} loss: {total_loss / len(dataset):.6f} {objective_note}")


def train_gmm_vae(model, data, epochs, component_centers=None, assignment_weight=0.0, assignment_mode="soft"):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    data_tensor = torch.tensor(data, dtype=torch.float32).to(next(model.parameters()).device)

    if component_centers is not None:
        labels = _nearest_component_labels(data_tensor, component_centers)
        dataset = TensorDataset(data_tensor, labels)
    else:
        dataset = TensorDataset(data_tensor)

    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0.0
        current_beta = min(1.0, 0.1 + epoch * 0.1)
        for batch_items in loader:
            batch = batch_items[0]
            labels_batch = batch_items[1] if len(batch_items) > 1 else None

            optimizer.zero_grad()
            output = model(batch)
            if len(output) == 5:
                recon, logits, mu, logvar, _ = output
                z0 = z = log_det = None
            else:
                recon, logits, mu, logvar, z0, z, log_det = output
            loss = model.loss_function(
                recon,
                batch,
                logits,
                mu,
                logvar,
                beta=current_beta,
                labels=labels_batch,
                assignment_weight=assignment_weight,
                assignment_mode=assignment_mode,
                z0=z0,
                z=z,
                log_det=log_det,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * batch.size(0)
        print(f"Epoch {epoch + 1}/{epochs} loss: {total_loss / len(dataset):.6f} beta: {current_beta:.2f}")



def plot_trajectory_2d(samples, title="Trajectory Plot", ax=None, color="blue", alpha=0.5, marker_size=3):
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    x = samples[:, 0]
    y = samples[:, 1]
    ax.plot(x, y, color=color, alpha=alpha, linewidth=0.8, zorder=1)
    ax.scatter(x, y, color=color, s=marker_size, alpha=0.7, zorder=2)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    return ax


def generate_initial_samples(modes, dim=None, samples_per_mode=100, cov_scale=1, rng=None):
    modes = np.asarray(modes)
    if dim is None:
        dim = modes.shape[1]
    else:
        assert modes.shape[1] == dim, f"the dim of mode({modes.shape[1]}) is not equal to dim ({dim})"

    if rng is None:
        rng = np.random.default_rng()

    cov = np.eye(dim) * cov_scale
    initial_samples = []

    for mean in modes:
        samples = rng.multivariate_normal(mean, cov, size=samples_per_mode)
        initial_samples.append(samples)

    return np.vstack(initial_samples)


def run_mmcde_and_save(problem, options, output_dir="."):
    mmcde = MMCDE(problem, options)
    results = mmcde.optimize()
    problem_name = problem["fitness_function"].__name__.lower()
    print(f"[{problem_name}] MMCDE: {results['n_function_evaluations']}, {results['best_so_far_y']}")

    clusters = results.get("clusters", [])
    values = results.get("values", [])

    print("\nClusters:")
    for c in clusters:
        print(c)
    print("\nValues:")
    for v in values:
        print(v)
    print("-" * 50)

    # Save to .npy files
    os.makedirs(output_dir, exist_ok=True)
    clusters_path = os.path.join(output_dir, f"{problem_name}_cluster.npy")
    values_path = os.path.join(output_dir, f"{problem_name}_value.npy")

    np.save(clusters_path, np.array(clusters))
    np.save(values_path, np.array(values))

    print(f"Saved clusters to: {clusters_path}")
    print(f"Saved values to:   {values_path}")

    return results


def save_dict_as_json(data, filepath):
    def convert(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    with open(filepath, "w") as f:
        json.dump(data, f, indent=4, default=convert)


def plot_mode(x, y, target, points, solved_values, output_dir):
    X, Y = np.meshgrid(x, y)
    XY = np.column_stack([X.ravel(), Y.ravel()])
    Z = target(XY)
    Z = Z.reshape(X.shape)
    solved_values = -solved_values
    # actural data
    actual_values = target(points)

    for i, (point, given_val, actual_val) in enumerate(zip(points, solved_values, actual_values)):
        print(
            f"Point {i + 1}: {point}, Given: {given_val:.6f}, Actual: {actual_val:.6f}, Diff: {abs(given_val - actual_val):.6f}"
        )

    plt.rcParams["font.size"] = 14
    plt.rcParams["axes.labelsize"] = 16
    plt.rcParams["legend.fontsize"] = 14
    plt.rcParams["xtick.labelsize"] = 14
    plt.rcParams["ytick.labelsize"] = 14

    # plot
    fig = plt.figure(figsize=(16, 14))
    ax1 = fig.add_subplot(111, projection="3d")

    surf = ax1.plot_surface(X, Y, Z, cmap="viridis", alpha=0.9, linewidth=0, antialiased=True, rstride=2, cstride=2)
    ax1.scatter(
        points[:, 0], points[:, 1], solved_values, c="red", s=80, marker="o", depthshade=True, label="Given points"
    )
    ax1.scatter(
        points[:, 0], points[:, 1], actual_values, c="blue", s=80, marker="^", depthshade=True, label="Actual values"
    )

    ax1.set_xticks(np.arange(0, 10.5, 1))
    ax1.set_yticks(np.arange(0, 10.5, 1))

    ax1.set_xlabel(r"$\theta_1$", fontsize=18, labelpad=12)
    ax1.set_ylabel(r"$\theta_2$", fontsize=18, labelpad=12)
    ax1.set_zlabel(r"$f(\theta)$", fontsize=18, labelpad=12)

    ax1.tick_params(axis="x", labelsize=14, pad=8)
    ax1.tick_params(axis="y", labelsize=14, pad=8)
    ax1.tick_params(axis="z", labelsize=14, pad=8)

    ax1.view_init(elev=30, azim=45)

    legend = ax1.legend(fontsize=16, loc="upper right", markerscale=1.2)
    legend.get_frame().set_alpha(0.8)

    cbar = fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=20)
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label("Density", fontsize=16)

    plt.tight_layout()
    fig.savefig(output_dir, dpi=400, bbox_inches="tight")
    plt.show()

    plt.rcParams.update(plt.rcParamsDefault)


def plot_samples(
    original_samples,
    adaptive_vae_mh_samples,
    diffusion_mh_samples,
    titles=None,
    figsize=(10, 8),
    colors=["black", "black", "green"],
    alpha=0.6,
    s=1,
    save_dir=None,
    filename_prefix=None,
    dpi=300,
    format="png",
):
    if titles is None:
        titles = ["Whole Random-Walk MH Samples", "Adaptive VAE-MH Samples", "Diffusion-MH Samples"]

    fig, axes = plt.subplots(1, 3, figsize=(figsize[0] * 3, figsize[1]))

    axes[0].scatter(original_samples[:, 0], original_samples[:, 1], color=colors[0], alpha=alpha, s=s)
    axes[0].set_title(titles[0], fontsize=14, fontweight="bold")
    axes[0].set_xlabel("X", fontsize=12)
    axes[0].set_ylabel("Y", fontsize=12)
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(
        adaptive_vae_mh_samples[:, 0],
        adaptive_vae_mh_samples[:, 1],
        color=colors[1],
        alpha=alpha,
        s=s,
    )
    axes[1].set_title(titles[1], fontsize=14, fontweight="bold")
    axes[1].set_xlabel("X", fontsize=12)
    axes[1].set_ylabel("Y", fontsize=12)
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(diffusion_mh_samples[:, 0], diffusion_mh_samples[:, 1], color=colors[2], alpha=alpha, s=s)
    axes[2].set_title(titles[2], fontsize=14, fontweight="bold")
    axes[2].set_xlabel("X", fontsize=12)
    axes[2].set_ylabel("Y", fontsize=12)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

        if filename_prefix is None:
            filename_prefix = "samples_comparison"

        combined_filepath = os.path.join(save_dir, f"{filename_prefix}_combined.{format}")
        plt.savefig(combined_filepath, dpi=dpi, bbox_inches="tight", format=format)
        print(f"Combined plot saved to: {combined_filepath}")

        for i, (samples, title, color) in enumerate(
            zip([original_samples, adaptive_vae_mh_samples, diffusion_mh_samples], titles, colors)
        ):
            plt.figure(figsize=figsize)
            plt.scatter(samples[:, 0], samples[:, 1], color=color, alpha=alpha, s=s)
            plt.title(title, fontsize=14, fontweight="bold")
            plt.xlabel("X", fontsize=12)
            plt.ylabel("Y", fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            individual_filepath = os.path.join(
                save_dir, f"{filename_prefix}_{title.lower().replace(' ', '_')}.{format}"
            )
            plt.savefig(individual_filepath, dpi=dpi, bbox_inches="tight", format=format)
            plt.close()
            print(f"Individual plot saved to: {individual_filepath}")

    return fig

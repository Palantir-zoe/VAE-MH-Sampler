import os

import arviz as az
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from pygtc import plotGTC

matplotlib.use('Agg')
matplotlib.rcParams['text.latex.preamble'] = r"\usepackage{amsmath}"
matplotlib.rc('text', usetex=True)


def ess_analysis(samples):
    """
    Calculate the Effective Sample Size (ESS) for each dimension of the samples.

    Parameters:
        samples: numpy array with shape (n_samples, n_dim)

    Returns:
        ess_dict: dict containing ESS for each parameter (named 'parameter0', 'parameter1', ...),
                  plus summary stats: 'min_ess', 'max_ess', 'mean_ess', 'total_samples'
    """
    samples = np.asarray(samples)
    if samples.ndim != 2:
        raise ValueError("Input `samples` must be a 2D array of shape (n_samples, n_dim).")

    n_samples, n_dim = samples.shape

    # Generate variable names: parameter0, parameter1, ..., parameter{n_dim-1}
    var_names = [f"parameter{i}" for i in range(n_dim)]

    # Reshape to (chain=1, draw=n_samples, n_dim) for ArViZ
    samples_3d = samples[np.newaxis, :, :]  # shape: (1, n_samples, n_dim)

    # Create a dictionary where keys are variable names and values are the corresponding 2D slices
    # This is the correct way to pass multi-variable data to convert_to_dataset in newer ArviZ versions
    data_dict = {}
    for i, name in enumerate(var_names):
        # Extract the i-th parameter across all draws and chains
        data_dict[name] = samples_3d[:, :, i]  # shape: (1, n_samples)

    # Convert the dict to an ArviZ InferenceData object
    dataset = az.convert_to_dataset(data_dict, group="posterior")

    # Compute ESS
    ess_result = az.ess(dataset)  # returns a dict-like xarray.Dataset

    # Extract ESS values into a standard Python dict
    ess_dict = {}
    for name in var_names:
        ess_dict[name] = float(ess_result[name].item())

    # Add summary statistics
    ess_values = list(ess_dict.values())
    ess_dict['min_ess'] = float(np.min(ess_values))
    ess_dict['max_ess'] = float(np.max(ess_values))
    ess_dict['mean_ess'] = float(np.mean(ess_values))
    ess_dict['total_samples'] = n_samples
    return ess_dict


def acf_plot(samples, max_lag=100, figsize=None, output_dir=None, prefix="acf_plot"):
    """
    Plot the autocorrelation function (ACF) for each parameter dimension.

    Parameters:
        samples: numpy array of shape (n_samples, n_dim)
        max_lag: int, maximum lag for autocorrelation
        figsize: tuple or None
        output_dir: str or None. If provided, save the plot to this directory.
        prefix: str, filename prefix for saved plot
    """
    samples = np.asarray(samples)
    if samples.ndim != 2:
        raise ValueError("Expected samples to be 2D: (n_samples, n_dim)")

    n_samples, n_dim = samples.shape
    var_names = [rf"$\theta_{i}$" for i in range(n_dim)]
    samples_3d = samples[np.newaxis, :, :]

    data_dict = {name: samples_3d[:, :, i] for i, name in enumerate(var_names)}
    dataset = az.convert_to_dataset(data_dict, group="posterior")

    axes = az.plot_autocorr(dataset, max_lag=max_lag)
    fig = axes[0].figure if n_dim == 1 else axes.flatten()[0].figure

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        png_path = os.path.join(output_dir, f"{prefix}_acf_plot.png")
        pdf_path = os.path.join(output_dir, f"{prefix}_acf_plot.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches='tight')
        fig.savefig(pdf_path, bbox_inches='tight')
        print(f"ACF plots saved to: {png_path} and {pdf_path}")

    plt.show()
    return fig


def plot_corner_10d(samples, save_dir="Results/figures", prefix="corner_plot", figsize=8):
    """
    Plot a 10-dimensional corner (triangle) plot using pygtc.

    Parameters:
        samples (np.ndarray): Shape (N, 10) 鈥?MCMC samples.
        save_dir (str): Directory to save the figure.
        prefix (str): Filename prefix (e.g., 'gaussian10D_adaptive_vae_mh' to
            'gaussian10D_adaptive_vae_mh_corner.png').
        figsize (float): Base size of the figure (passed to plotGTC).

    Returns:
        None. Saves .png and .pdf files.
    """
    samples = np.asarray(samples)
    if samples.shape[1] != 10:
        raise ValueError(f"Expected 10D samples, got {samples.shape[1]} dimensions.")

    # Parameter names: 胃鈧?to 胃鈧佲個
    param_names = [rf"$\theta_{i}$" for i in range(1, 11)]

    # Create output directory
    os.makedirs(save_dir, exist_ok=True)

    # Plot with pygtc
    fig = plotGTC(
        chains=[samples],
        paramNames=param_names,
        nContourLevels=3,
        do1dPlots=True,
        nBins=50,
        figureSize=figsize,
        customLabelFont={'family': 'serif', 'size': 14},
        customTickFont={'family': 'serif', 'size': 12}
    )

    # Save
    png_path = os.path.join(save_dir, f"{prefix}_corner.png")
    pdf_path = os.path.join(save_dir, f"{prefix}_corner.pdf")

    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    print(f"Corner plot saved: {png_path}")

    plt.close(fig)


def plot_2d_corner_gtc(samples, Ranges, names, outdir=".", filename_prefix="corner"):
    os.makedirs(outdir, exist_ok=True)
    GTC = plotGTC(
        chains=[samples],
        paramRanges=Ranges,
        paramNames=names,
        nContourLevels=3,
        do1dPlots=True,
        nBins=50,
        figureSize=5,
        customLabelFont={'family': 'Times New Roman', 'size': 15},
        customLegendFont={'family': 'Times New Roman', 'size': 20},
        customTickFont={'family': 'Times New Roman', 'size': 15},
        legendMarker='None'
    )

    # Save with custom name
    pdf_path = os.path.join(outdir, f"{filename_prefix}.pdf")
    png_path = os.path.join(outdir, f"{filename_prefix}.png")

    GTC.savefig(pdf_path, bbox_inches='tight')
    GTC.savefig(png_path, dpi=300, bbox_inches='tight')


def plot_traceplot(samples, title="Trace Plot", save_prefix="traceplot", save_dir=".", max_points=None):
    samples = np.asarray(samples)
    if samples.shape[1] != 2:
        raise ValueError("samples must be of shape (N, 2)")

    if max_points is not None and len(samples) > max_points:
        samples = samples[:max_points]
        title += f" (first {max_points} steps)"

    x, y = samples[:, 0], samples[:, 1]

    plt.figure(figsize=(8, 6))
    plt.plot(x, y, color='darkblue', alpha=0.8, linewidth=0.3, zorder=1)
    plt.scatter(x, y, s=4, color='blue', alpha=0.8, zorder=2)  # 浣跨敤绾㈣壊鐐规洿閱掔洰

    plt.title(title)
    plt.xlabel(r"$x$")
    plt.ylabel(r"$y$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    png_path = os.path.join(save_dir, f"{save_prefix}.png")
    pdf_path = os.path.join(save_dir, f"{save_prefix}.pdf")

    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.show()
    plt.close()

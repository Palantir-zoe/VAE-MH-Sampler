import math

import torch
import torch.nn.functional as F


def normalize_decoder_likelihood(name):
    value = str(name).replace("-", "_").lower()
    aliases = {
        "gaussian": "gaussian",
        "mse": "gaussian",
        "normal": "gaussian",
        "student": "student_t",
        "student_t": "student_t",
        "studentt": "student_t",
        "t": "student_t",
    }
    if value not in aliases:
        allowed = ", ".join(sorted(set(aliases.values())))
        raise ValueError(f"Unsupported decoder_likelihood={name}. Supported: {allowed}")
    return aliases[value]


def reconstruction_loss(recon_x, x, likelihood="gaussian", df=5.0, scale=1.0):
    likelihood = normalize_decoder_likelihood(likelihood)
    if likelihood == "gaussian":
        return F.mse_loss(recon_x, x, reduction="none").sum(dim=-1)

    df = float(df)
    scale = float(scale)
    if df <= 0:
        raise ValueError("Student-t decoder df must be positive.")
    if scale <= 0:
        raise ValueError("Student-t decoder scale must be positive.")

    residual = (x - recon_x) / scale
    # Negative log Student-t likelihood, summed over dimensions.
    const = math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi) - math.log(scale)
    log_prob = const - 0.5 * (df + 1.0) * torch.log1p(residual.pow(2) / df)
    return -torch.sum(log_prob, dim=-1)


def add_decoder_noise(mean_x, likelihood="gaussian", df=5.0, scale=1.0):
    likelihood = normalize_decoder_likelihood(likelihood)
    if likelihood == "gaussian":
        return mean_x

    if scale <= 0:
        raise ValueError("Student-t decoder scale must be positive.")
    dist = torch.distributions.StudentT(df=float(df))
    noise = dist.sample(mean_x.shape).to(mean_x.device) * float(scale)
    return mean_x + noise

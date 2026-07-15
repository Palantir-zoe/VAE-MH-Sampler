import math

import torch
import torch.nn as nn
from normflows.flows import (
    CoupledRationalQuadraticSpline,
    MaskedAffineAutoregressive,
    MaskedAffineFlow,
    Planar,
)

from src.VAEs.decoder_likelihoods import add_decoder_noise, normalize_decoder_likelihood, reconstruction_loss


FLOW_ALIASES = {
    "realnvp": "realnvp",
    "maskedaffine": "realnvp",
    "masked_affine": "realnvp",
    "maf": "maf",
    "maskedautoregressive": "maf",
    "masked_autoregressive": "maf",
    "planar": "planar",
    "spline": "neural_spline",
    "neuralspline": "neural_spline",
    "neural_spline": "neural_spline",
    "rqnsf": "neural_spline",
}
LOG_2PI = math.log(2.0 * math.pi)


class VAE_Flow(nn.Module):
    """
    VAE with Normalizing Flow
    Architecture: x -> Encoder -> z0 ~ q(z0|x) -> Flow -> z -> Decoder -> x'
    """

    def __init__(
        self,
        input_dim,
        latent_dim,
        flow_type="RealNVP",
        num_flows=3,
        hidden_dim=128,
        min_logvar=-8.0,
        max_logvar=6.0,
        decoder_likelihood="gaussian",
        decoder_df=5.0,
        decoder_scale=1.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.flow_type = self._normalize_flow_type(flow_type)
        self.num_flows = num_flows
        self.min_logvar = min_logvar
        self.max_logvar = max_logvar
        self.decoder_likelihood = normalize_decoder_likelihood(decoder_likelihood)
        self.decoder_df = decoder_df
        self.decoder_scale = decoder_scale

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim * 2, input_dim),
        )

        self.flows = self._build_flows()

    @staticmethod
    def _normalize_flow_type(flow_type):
        normalized = str(flow_type).replace("-", "_").replace(" ", "_").lower()
        if normalized not in FLOW_ALIASES:
            allowed = ", ".join(sorted(FLOW_ALIASES))
            raise ValueError(f"Unsupported flow_type: {flow_type}. Supported aliases: {allowed}")
        return FLOW_ALIASES[normalized]

    def _build_flows(self):
        flows = []
        if self.num_flows <= 0:
            return nn.ModuleList(flows)
        if self.latent_dim < 2 and self.flow_type in {"realnvp", "maf", "neural_spline"}:
            raise ValueError(f"{self.flow_type} needs latent_dim >= 2.")

        for i in range(self.num_flows):
            mask = torch.tensor(
                [1 if j % 2 == 0 else 0 for j in range(self.latent_dim)],
                dtype=torch.float32,
            )
            if i % 2 == 1:
                mask = 1.0 - mask

            if self.flow_type == "realnvp":
                s_net = nn.Sequential(
                    nn.Linear(self.latent_dim, self.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.LeakyReLU(0.2),
                    nn.Linear(self.hidden_dim, self.latent_dim),
                    nn.Tanh(),
                )
                t_net = nn.Sequential(
                    nn.Linear(self.latent_dim, self.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.LeakyReLU(0.2),
                    nn.Linear(self.hidden_dim, self.latent_dim),
                )
                flow = MaskedAffineFlow(mask, t_net, s_net)
            elif self.flow_type == "maf":
                flow = MaskedAffineAutoregressive(self.latent_dim, hidden_features=self.hidden_dim)
            elif self.flow_type == "planar":
                flow = Planar((self.latent_dim,), act="leaky_relu")
            elif self.flow_type == "neural_spline":
                flow = CoupledRationalQuadraticSpline(
                    self.latent_dim,
                    1,
                    self.hidden_dim,
                    reverse_mask=(i % 2 == 0),
                )
            else:
                raise ValueError(f"Unsupported flow_type: {self.flow_type}")

            flows.append(flow)
        return nn.ModuleList(flows)

    def encode(self, x):
        h = self.encoder(x)
        mu, logvar = h.chunk(2, dim=1)
        return mu, logvar.clamp(self.min_logvar, self.max_logvar)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def _apply_flows(self, z0):
        z = z0
        log_det = torch.zeros(z0.size(0), device=z0.device)
        for flow in self.flows:
            z, ld = flow(z)
            log_det += ld
        return z, log_det

    def forward(self, x):
        mu, logvar = self.encode(x)
        z0 = self.reparameterize(mu, logvar)
        z, log_det = self._apply_flows(z0)
        recon = self.decode(z)
        return recon, mu, logvar, z0, z, log_det

    @staticmethod
    def _log_normal_standard(z):
        return -0.5 * torch.sum(LOG_2PI + z.pow(2), dim=-1)

    @staticmethod
    def _log_normal_diag(z, mu, logvar):
        inv_var = torch.exp(-logvar)
        return -0.5 * torch.sum(
            LOG_2PI + logvar + (z - mu).pow(2) * inv_var,
            dim=-1,
        )

    def kl_divergence(self, z0, z, mu, logvar, log_det):
        log_q_z0 = self._log_normal_diag(z0, mu, logvar)
        log_q_z = log_q_z0 - log_det
        log_p_z = self._log_normal_standard(z)
        return log_q_z - log_p_z

    def loss_function(self, recon_x, x, mu, logvar, log_det, beta=1.0, z0=None, z=None):
        recon_loss = reconstruction_loss(
            recon_x,
            x,
            likelihood=self.decoder_likelihood,
            df=self.decoder_df,
            scale=self.decoder_scale,
        ).mean()
        if z0 is None or z is None:
            kl_base = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            total_kl = kl_base - log_det
        else:
            total_kl = self.kl_divergence(z0, z, mu, logvar, log_det)
        total_kl = total_kl.mean()
        return recon_loss + beta * total_kl

    def iwae_loss_function(self, x, num_importance_samples=5):
        if num_importance_samples < 1:
            raise ValueError("num_importance_samples must be at least 1.")

        mu, logvar = self.encode(x)
        batch_size = x.size(0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn(
            num_importance_samples,
            batch_size,
            self.latent_dim,
            device=x.device,
        )
        z0 = mu.unsqueeze(0) + eps * std.unsqueeze(0)

        flat_z0 = z0.reshape(num_importance_samples * batch_size, self.latent_dim)
        flat_z, flat_log_det = self._apply_flows(flat_z0)
        z = flat_z.view(num_importance_samples, batch_size, self.latent_dim)
        log_det = flat_log_det.view(num_importance_samples, batch_size)

        recon = self.decode(flat_z).view(num_importance_samples, batch_size, self.input_dim)
        x_expanded = x.unsqueeze(0).expand_as(recon)

        log_px_z = -reconstruction_loss(
            recon,
            x_expanded,
            likelihood=self.decoder_likelihood,
            df=self.decoder_df,
            scale=self.decoder_scale,
        )
        log_pz = self._log_normal_standard(z)
        log_q_z0 = self._log_normal_diag(z0, mu.unsqueeze(0), logvar.unsqueeze(0))
        log_q_z = log_q_z0 - log_det
        log_weights = log_px_z + log_pz - log_q_z
        log_mean_weight = torch.logsumexp(log_weights, dim=0) - math.log(num_importance_samples)
        return -log_mean_weight.mean()

    def generate(self, n_samples):
        self.eval()
        with torch.no_grad():
            device = next(self.parameters()).device
            z = torch.randn(n_samples, self.latent_dim, device=device)
            x = self.decode(z)
            x = add_decoder_noise(x, self.decoder_likelihood, self.decoder_df, self.decoder_scale)
            return x.cpu().numpy()
            
    def reconstruct(self, x):
        self.eval()
        with torch.no_grad():
            mu, logvar = self.encode(x)
            z0 = self.reparameterize(mu, logvar)
            z, _ = self._apply_flows(z0)
            return self.decode(z)

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from normflows.flows import (
    CoupledRationalQuadraticSpline,
    MaskedAffineAutoregressive,
    MaskedAffineFlow,
    Planar,
)

from src.VAEs.VAE_flows import FLOW_ALIASES
from src.VAEs.decoder_likelihoods import add_decoder_noise, normalize_decoder_likelihood, reconstruction_loss


LOG_2PI = math.log(2.0 * math.pi)


class GMMVAE(nn.Module):
    """
    Component-conditioned VAE with a learnable Gaussian-mixture latent prior.

    Generative model:
        c ~ Cat(pi)
        z ~ N(mu_c, diag(sigma_c^2))
        x ~ decoder(z, c)
    """

    def __init__(
        self,
        input_dim,
        latent_dim,
        n_components,
        hidden_dim=128,
        component_centers=None,
        flow_type=None,
        num_flows=0,
        decoder_likelihood="gaussian",
        decoder_df=5.0,
        decoder_scale=1.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_components = n_components
        self.hidden_dim = hidden_dim
        self.uses_component_centers = component_centers is not None
        self.num_flows = num_flows
        self.flow_type = self._normalize_flow_type(flow_type) if self.num_flows > 0 else None
        self.decoder_likelihood = normalize_decoder_likelihood(decoder_likelihood)
        self.decoder_df = decoder_df
        self.decoder_scale = decoder_scale

        if component_centers is None:
            self.register_buffer("component_centers", torch.empty(0))
        else:
            centers = torch.tensor(component_centers, dtype=torch.float32)
            if centers.shape != (n_components, input_dim):
                raise ValueError(
                    f"component_centers must have shape {(n_components, input_dim)}, got {tuple(centers.shape)}."
                )
            self.register_buffer("component_centers", centers)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
        )
        self.component_logits = nn.Linear(hidden_dim, n_components)
        self.q_mu = nn.Linear(hidden_dim, n_components * latent_dim)
        self.q_logvar = nn.Linear(hidden_dim, n_components * latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + n_components, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, input_dim),
        )
        if self.uses_component_centers:
            nn.init.zeros_(self.decoder[-1].weight)
            nn.init.zeros_(self.decoder[-1].bias)

        self.prior_logits = nn.Parameter(torch.zeros(n_components))
        self.prior_mu = nn.Parameter(torch.randn(n_components, latent_dim) * 0.05)
        self.prior_logvar = nn.Parameter(torch.zeros(n_components, latent_dim))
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
        logits = self.component_logits(h)
        mu = self.q_mu(h).view(-1, self.n_components, self.latent_dim)
        logvar = self.q_logvar(h).view(-1, self.n_components, self.latent_dim).clamp(-8.0, 6.0)
        return logits, mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, component_ids):
        one_hot = F.one_hot(component_ids, self.n_components).float().to(z.device)
        decoder_input = torch.cat([z, one_hot], dim=-1)
        decoded = self.decoder(decoder_input)
        if self.uses_component_centers:
            decoded = decoded + self.component_centers[component_ids]
        return decoded

    def _apply_flows(self, z0):
        if self.num_flows <= 0:
            return z0, torch.zeros(z0.size(0), device=z0.device)

        z = z0
        log_det = torch.zeros(z0.size(0), device=z0.device)
        for flow in self.flows:
            z, ld = flow(z)
            log_det += ld
        return z, log_det

    def forward(self, x):
        logits, mu, logvar = self.encode(x)
        z0 = self.reparameterize(mu, logvar)

        batch_size = x.size(0)
        component_ids = torch.arange(self.n_components, device=x.device)
        component_ids = component_ids.unsqueeze(0).expand(batch_size, -1).reshape(-1)
        z, log_det = self._apply_flows(z0.reshape(-1, self.latent_dim))
        z = z.view(batch_size, self.n_components, self.latent_dim)
        log_det = log_det.view(batch_size, self.n_components)
        recon = self.decode(z.reshape(-1, self.latent_dim), component_ids)
        recon = recon.view(batch_size, self.n_components, self.input_dim)
        return recon, logits, mu, logvar, z0, z, log_det

    @staticmethod
    def _log_normal_diag(z, mu, logvar):
        inv_var = torch.exp(-logvar)
        return -0.5 * torch.sum(
            LOG_2PI + logvar + (z - mu).pow(2) * inv_var,
            dim=-1,
        )

    def component_kl(self, mu, logvar, z0=None, z=None, log_det=None):
        prior_mu = self.prior_mu.unsqueeze(0)
        prior_logvar = self.prior_logvar.unsqueeze(0).clamp(-8.0, 6.0)

        if z0 is None or z is None or log_det is None or self.num_flows <= 0:
            return 0.5 * torch.sum(
                prior_logvar
                - logvar
                + (torch.exp(logvar) + (mu - prior_mu).pow(2)) / torch.exp(prior_logvar)
                - 1.0,
                dim=-1,
            )

        log_q_z0 = self._log_normal_diag(z0, mu, logvar)
        log_q_z = log_q_z0 - log_det
        log_p_z = self._log_normal_diag(z, prior_mu, prior_logvar)
        return log_q_z - log_p_z

    def loss_function(
        self,
        recon_x,
        x,
        logits,
        mu,
        logvar,
        beta=1.0,
        labels=None,
        assignment_weight=0.0,
        assignment_mode="soft",
        z0=None,
        z=None,
        log_det=None,
    ):
        q_c = F.softmax(logits, dim=-1)
        log_q_c = F.log_softmax(logits, dim=-1)
        log_p_c = F.log_softmax(self.prior_logits, dim=-1).unsqueeze(0)

        x_expanded = x.unsqueeze(1).expand_as(recon_x)
        recon_loss = reconstruction_loss(
            recon_x,
            x_expanded,
            likelihood=self.decoder_likelihood,
            df=self.decoder_df,
            scale=self.decoder_scale,
        )

        kl_z = self.component_kl(mu, logvar, z0=z0, z=z, log_det=log_det)
        kl_c = torch.sum(q_c * (log_q_c - log_p_c), dim=-1)

        if labels is not None and assignment_mode == "hard":
            batch_indices = torch.arange(x.size(0), device=x.device)
            loss_per_sample = recon_loss[batch_indices, labels] + beta * kl_z[batch_indices, labels] + beta * kl_c
        else:
            loss_per_sample = torch.sum(q_c * (recon_loss + beta * kl_z), dim=-1) + beta * kl_c

        loss = loss_per_sample.mean()

        if labels is not None and assignment_weight > 0.0:
            loss = loss + assignment_weight * F.cross_entropy(logits, labels)
        return loss

    def generate(self, n_samples, balanced=False, component_probs="learned"):
        self.eval()
        with torch.no_grad():
            device = next(self.parameters()).device
            if balanced:
                component_ids = torch.arange(self.n_components, device=device).repeat(
                    int(np.ceil(n_samples / self.n_components))
                )[:n_samples]
                component_ids = component_ids[torch.randperm(n_samples, device=device)]
            elif component_probs == "uniform":
                component_ids = torch.randint(self.n_components, (n_samples,), device=device)
            else:
                probs = F.softmax(self.prior_logits, dim=-1)
                component_ids = torch.multinomial(probs, n_samples, replacement=True)

            mu = self.prior_mu[component_ids]
            logvar = self.prior_logvar[component_ids].clamp(-8.0, 6.0)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            x = self.decode(z, component_ids)
            x = add_decoder_noise(x, self.decoder_likelihood, self.decoder_df, self.decoder_scale)
            return x.cpu().numpy()

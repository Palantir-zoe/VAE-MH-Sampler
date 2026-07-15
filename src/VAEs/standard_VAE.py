import math

import torch
import torch.nn as nn

from src.VAEs.decoder_likelihoods import add_decoder_noise, normalize_decoder_likelihood, reconstruction_loss

LOG_2PI = math.log(2.0 * math.pi)


class VAE(nn.Module):
    """
    standard VAE (Variational Autoencoder)
     x -> Encoder -> z ~ q(z|x) -> Decoder -> x'
    """

    def __init__(
        self,
        input_dim,
        latent_dim,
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

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z

    @staticmethod
    def kl_divergence(mu, logvar):
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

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

    def loss_function(self, recon_x, x, mu, logvar, beta=1.0):
        recon_loss = reconstruction_loss(
            recon_x,
            x,
            likelihood=self.decoder_likelihood,
            df=self.decoder_df,
            scale=self.decoder_scale,
        ).mean()
        kl_div = self.kl_divergence(mu, logvar).mean()
        return recon_loss + beta * kl_div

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
        z = mu.unsqueeze(0) + eps * std.unsqueeze(0)

        flat_z = z.reshape(num_importance_samples * batch_size, self.latent_dim)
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
        log_qz_x = self._log_normal_diag(z, mu.unsqueeze(0), logvar.unsqueeze(0))
        log_weights = log_px_z + log_pz - log_qz_x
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
            z = self.reparameterize(mu, logvar)
            return self.decode(z)

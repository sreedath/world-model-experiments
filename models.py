"""
World Model v4: VAE with position-aware latent.

Key changes from v3:
  1. Reward head takes (z_next + action) -- action-dependent rewards
  2. NEW: Position head predicts (x, z, heading) from z -- forces positional encoding
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DIM = 256
ACTION_DIM = 3
ACTION_EMB_DIM = 64
IMG_SIZE = 128


def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + std * eps


def kl_divergence(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


class Encoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),     # 64
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),    # 32
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),   # 16
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.ReLU(),  # 8
        )
        self.flat_dim = 256 * 8 * 8
        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)

    def forward(self, x):
        h = self.conv(x).reshape(x.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return reparameterize(mu, logvar), mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 8 * 8)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, z):
        h = F.relu(self.fc(z)).reshape(z.size(0), 256, 8, 8)
        return self.deconv(h)


class ActionEncoder(nn.Module):
    def __init__(self, action_dim=ACTION_DIM, emb_dim=ACTION_EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, emb_dim), nn.ReLU(),
            nn.Linear(emb_dim, emb_dim), nn.ReLU(),
        )

    def forward(self, a):
        return self.net(a)


class TransitionModel(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, emb_dim=ACTION_EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + emb_dim, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)
        self.residual = nn.Linear(latent_dim, latent_dim)

    def forward(self, z, a_emb):
        h = self.net(torch.cat([z, a_emb], dim=-1))
        mu_next = self.fc_mu(h) + self.residual(z)
        logvar_next = self.fc_logvar(h)
        return reparameterize(mu_next, logvar_next), mu_next, logvar_next


class RewardHead(nn.Module):
    """Takes latent + action. Reward can depend on action (e.g., backward penalty)."""
    def __init__(self, latent_dim=LATENT_DIM, emb_dim=ACTION_EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + emb_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, z, a_emb):
        return self.net(torch.cat([z, a_emb], dim=-1))


class PositionHead(nn.Module):
    """Predicts (x, z, heading) from latent. Auxiliary task forces positional encoding."""
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3),  # (x, z, heading)
        )

    def forward(self, z):
        return self.net(z)


class WorldModelV4(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, action_dim=ACTION_DIM, emb_dim=ACTION_EMB_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.action_encoder = ActionEncoder(action_dim, emb_dim)
        self.transition = TransitionModel(latent_dim, emb_dim)
        self.reward_head = RewardHead(latent_dim, emb_dim)
        self.position_head = PositionHead(latent_dim)

    def forward(self, obs, action):
        z, mu, logvar = self.encoder(obs)
        obs_recon = self.decoder(z)

        a_emb = self.action_encoder(action)
        z_next, mu_next, logvar_next = self.transition(z, a_emb)
        obs_pred = self.decoder(z_next)
        reward_pred = self.reward_head(z_next, a_emb)

        # Auxiliary: predict position from z (forces z to encode position)
        pos_pred = self.position_head(z)

        return {
            "obs_recon": obs_recon,
            "obs_pred": obs_pred,
            "reward_pred": reward_pred,
            "pos_pred": pos_pred,
            "mu": mu, "logvar": logvar,
            "mu_next": mu_next, "logvar_next": logvar_next,
            "z": z, "z_next": z_next,
        }

    def encode(self, obs, deterministic=False):
        z, mu, logvar = self.encoder(obs)
        return mu if deterministic else z

    def predict_next(self, z, action, deterministic=False):
        a_emb = self.action_encoder(action)
        z_next, mu_next, logvar_next = self.transition(z, a_emb)
        return mu_next if deterministic else z_next

    def decode(self, z):
        return self.decoder(z)

    def predict_reward(self, z, action):
        a_emb = self.action_encoder(action)
        return self.reward_head(z, a_emb)

    def predict_position(self, z):
        return self.position_head(z)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def get_architecture_summary(self):
        comps = {
            "encoder": self.encoder,
            "decoder": self.decoder,
            "action_encoder": self.action_encoder,
            "transition": self.transition,
            "reward_head": self.reward_head,
            "position_head": self.position_head,
        }
        return {
            "type": "VAE World Model v4 (position-aware)",
            "latent_dim": self.latent_dim,
            "components": {
                name: sum(p.numel() for p in m.parameters())
                for name, m in comps.items()
            },
            "total_params": self.count_parameters(),
        }

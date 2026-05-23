import torch
import torch.nn as nn
import torch.nn.functional as F
from models.components import ConvBlock, DeconvBlock

from config import INPUT_CHANNELS, LEVEL_HEIGHT, LEVEL_WIDTH, LATENT_DIM

class VAE(nn.Module):
    def __init__(
        self,
        input_channels=INPUT_CHANNELS,
        height=LEVEL_HEIGHT,
        width=LEVEL_WIDTH,
        latent_dim=LATENT_DIM,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.height = height
        self.width = width
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            ConvBlock(input_channels, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128)
        )

        # Feature map size after conv
        self.feature_dim = 128 * 2 * 8
        self.fc_mu = nn.Linear(self.feature_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.feature_dim, latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.feature_dim)
        self.decoder = nn.Sequential(
            DeconvBlock(128, 64),
            DeconvBlock(64, 32),
            nn.ConvTranspose2d(32, input_channels, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, x):
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)

        return mu + eps * std

    def decode(self, z):
        x = self.decoder_input(z)
        x = x.view(-1, 128, 2, 8)
        x = self.decoder(x)

        return x

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)

        return reconstruction, mu, logvar
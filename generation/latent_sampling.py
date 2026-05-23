import torch
from config import DEVICE

# ==========================================
# Random Gaussian Sampling
# ==========================================

def sample_random_latent(batch_size=1, latent_dim=32, device=DEVICE):
    z = torch.randn(batch_size, latent_dim, device=device)
    return z


# ==========================================
# Nearby Sampling
# ==========================================

def sample_nearby_latent(base_z, noise_scale=0.1):
    noise = torch.randn_like(base_z) * noise_scale
    return base_z + noise


# ==========================================
# Linear Interpolation
# ==========================================

def interpolate_latent(z1, z2, alpha):
    """
    alpha:
        0.0 -> z1
        1.0 -> z2
    """
    return (1 - alpha) * z1 + alpha * z2
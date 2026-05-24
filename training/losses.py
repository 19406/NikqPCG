import torch.nn.functional as F
import torch
from config import TILE_WEIGHTS

def vae_loss(recon_x, x, mu, logvar, beta=1.0):

    """
    recon_x:
        logits from decoder
        shape = [B, C, H, W]

    x:
        one-hot target
        shape = [B, C, H, W]
    """

    device = recon_x.device
    weights = TILE_WEIGHTS.to(device)

    # convert one-hot -> class indices
    targets = x.argmax(dim=1)

    # weighted reconstruction loss
    recon_loss = F.cross_entropy(recon_x, targets, weight=weights, reduction="mean")

    # KL divergence
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss
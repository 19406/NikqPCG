import torch.nn.functional as F
import torch

def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    """
    recon_x: reconstructed logits
    x: target one-hot tensor
    """

    # Reconstruction loss
    recon_loss = F.cross_entropy(recon_x, x.argmax(dim=1), reduction="mean")

    # KL divergence
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total_loss = recon_loss + beta * kl_loss

    return total_loss, recon_loss, kl_loss
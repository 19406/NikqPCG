from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim import Adam

from models.vae import VAE
from data.datasets import LevelDataset
from training.losses import vae_loss
from config import DEVICE, EPOCHS, BATCH_SIZE, LEARNING_RATE, BETA, PROCESSED_DATA_DIR, CHECKPOINT_DIR

def train():
    dataset = LevelDataset(PROCESSED_DATA_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    model = VAE().to(DEVICE)

    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        
        total_loss = 0
        for batch in dataloader:
            batch = batch.to(DEVICE)
            recon, mu, logvar = model(batch)
            loss, recon_loss, kl_loss = vae_loss(recon, batch, mu, logvar, beta=BETA)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)

        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

        torch.save(model.state_dict(), CHECKPOINT_DIR / "vae.pt")

if __name__ == "__main__":
    train()
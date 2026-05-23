from pathlib import Path

import torch
from torch.utils.data import Dataset
from config import PROCESSED_DATA_DIR

class LevelDataset(Dataset):
    def __init__(self, data_dir=PROCESSED_DATA_DIR):
        self.files = sorted(Path(data_dir).glob("*.pt"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        tensor = torch.load(self.files[idx])
        return tensor
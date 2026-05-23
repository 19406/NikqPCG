from pathlib import Path

import torch
import torch.nn.functional as F

from config import TILE_MAPPING, RAW_DATA_DIR, PROCESSED_DATA_DIR, NUM_TILE_TYPES

def encode_level(level_lines):
    grid = []
    for line in level_lines:
        row = [TILE_MAPPING[c] for c in line]
        grid.append(row)

    tensor = torch.tensor(grid, dtype=torch.long)
    return tensor

def one_hot_encode(tensor, num_classes=NUM_TILE_TYPES):
    tensor = F.one_hot(tensor, num_classes=num_classes)

    # (H, W, C) -> (C, H, W)
    tensor = tensor.permute(2, 0, 1).float()
    return tensor

def process_file(path):
    with open(path, "r") as f:
        lines = [line.strip() for line in f.readlines()]

    tensor = encode_level(lines)
    tensor = one_hot_encode(tensor)
    save_path = PROCESSED_DATA_DIR / f"{path.stem}.pt"
    torch.save(tensor, save_path)
    print(f"Processed: {path.name}")


def main():
    files = list(RAW_DATA_DIR.glob("*.txt"))
    for path in files: process_file(path)

    print("Done preprocessing dataset.")

if __name__ == "__main__":
    main()
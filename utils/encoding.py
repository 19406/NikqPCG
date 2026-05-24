import torch
import torch.nn.functional as F

from config import TILE_MAPPING, IDX_TO_TILE, NUM_TILE_TYPES


# ==========================================
# Text Level -> Integer Grid
# ==========================================

def encode_level(level_lines):
    grid = []
    for line in level_lines:
        row = [TILE_MAPPING[c] for c in line]
        grid.append(row)

    tensor = torch.tensor(grid, dtype=torch.long)
    return tensor

# ==========================================
# Integer Grid -> One Hot
# ==========================================

def one_hot_encode(tensor):
    tensor = F.one_hot(tensor, num_classes=NUM_TILE_TYPES)

    # (H, W, C)
    # ->
    # (C, H, W)
    tensor = tensor.permute(2, 0, 1).float()
    return tensor

# ==========================================
# Text Level -> Tensor
# ==========================================

def level_to_tensor(level_str):
    lines = level_str.split("\n")
    tensor = encode_level(lines)
    tensor = one_hot_encode(tensor)
    return tensor

# ==========================================
# Tensor -> Integer Grid
# ==========================================

def tensor_to_grid(tensor):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
    grid = tensor.argmax(dim=0)
    return grid.numpy()


# ==========================================
# Tensor -> Text Level
# ==========================================

def tensor_to_level(tensor):
    grid = tensor_to_grid(tensor)

    lines = []
    for row in grid:
        line = ""
        for tile_idx in row:
            line += IDX_TO_TILE[int(tile_idx)]
        lines.append(line)

    return "\n".join(lines)
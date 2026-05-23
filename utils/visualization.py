from pathlib import Path

import torch
from PIL import Image
from config import IDX_TO_TILE, ASSET_DIR, SAVE_DIR, TILE_SIZE, TILE_MAPPING

TILE_ASSETS = {
    ".": Image.open(ASSET_DIR / "empty.png"),
    "X": Image.open(ASSET_DIR / "ground.png"),
    "C": Image.open(ASSET_DIR / "coin.png"),
    "E": Image.open(ASSET_DIR / "enemy.png"),
    "P": Image.open(ASSET_DIR / "player.png"),
    "G": Image.open(ASSET_DIR / "goal.png"),
}

# ======================================
# Tensor-based Visualization
# ======================================

def tensor_to_grid(tensor):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()

    grid = tensor.argmax(dim=0)
    return grid.numpy()

def render_level(tensor, tile_size=TILE_SIZE):
    grid = tensor_to_grid(tensor)
    height, width = grid.shape
    canvas = Image.new("RGBA", (width * tile_size, height * tile_size))

    for y in range(height):
        for x in range(width):
            tile_idx = int(grid[y][x])
            tile_char = IDX_TO_TILE[tile_idx]
            tile_image = TILE_ASSETS[tile_char]
            tile_image = tile_image.resize((tile_size, tile_size))
            canvas.paste(tile_image, (x * tile_size, y * tile_size))

    return canvas

def save_rendered_level(tensor, filename="level.png"):
    image = render_level(tensor)
    save_path = SAVE_DIR / filename
    image.save(save_path)
    print(f"Saved rendered level: {save_path}")

# ======================================
# String-based Visualization
# ======================================

def level_string_to_grid(level_str):
    lines = level_str.split("\n")
    grid = []
    for line in lines:
        row = [TILE_MAPPING[c] for c in line]
        grid.append(row)

    return grid

def render_level_string(level_str, tile_size=TILE_SIZE):
    grid = level_string_to_grid(level_str)
    height = len(grid)
    width = len(grid[0])
    canvas = Image.new("RGBA", (width * tile_size, height * tile_size))

    for y in range(height):
        for x in range(width):
            tile_idx = grid[y][x]
            tile_char = IDX_TO_TILE[tile_idx]
            tile_image = TILE_ASSETS[tile_char]
            tile_image = tile_image.resize((tile_size, tile_size))
            canvas.paste(tile_image, (x * tile_size, y * tile_size))

    return canvas

def save_rendered_level_string(level_str, filename="level.png"):
    image = render_level_string(level_str)
    save_path = SAVE_DIR / filename
    image.save(save_path)
    print(f"Saved rendered level: {save_path}")
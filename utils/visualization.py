from PIL import Image
from config import IDX_TO_TILE, ASSET_DIR, SAVE_DIR, TILE_SIZE, TILE_MAPPING
from utils.encoding import tensor_to_grid

TILE_ASSETS = {
    ".": Image.open(ASSET_DIR / "empty.png"),
    "X": Image.open(ASSET_DIR / "ground.png"),
    "C": Image.open(ASSET_DIR / "coin.png"),
    "E": Image.open(ASSET_DIR / "enemy.png"),
    "P": Image.open(ASSET_DIR / "player.png"),
    "G": Image.open(ASSET_DIR / "goal.png"),
}

# ======================================
# Shared render function
# ======================================

def render_grid(grid, tile_size=TILE_SIZE):
    height = len(grid)
    width = len(grid[0])
    canvas = Image.new("RGBA", (width * tile_size, height * tile_size))

    for y in range(height):
        for x in range(width):
            tile_idx = int(grid[y][x])
            tile_char = IDX_TO_TILE[tile_idx]
            tile_image = TILE_ASSETS[tile_char]
            tile_image = tile_image.resize((tile_size, tile_size))
            canvas.paste(tile_image, (x * tile_size, y * tile_size))

    return canvas

# ======================================
# Tensor-based Visualization
# ======================================

def render_level(tensor, tile_size=TILE_SIZE):
    grid = tensor_to_grid(tensor)
    return render_grid(grid, tile_size)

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
    return render_grid(grid, tile_size)

def save_rendered_level_string(level_str, filename="level.png"):
    image = render_level_string(level_str)
    save_path = SAVE_DIR / filename
    image.save(save_path)
    print(f"Saved rendered level: {save_path}")
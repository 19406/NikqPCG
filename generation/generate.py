import random

import torch
import torch.nn.functional as F

from models.vae import VAE
from utils.encoding import tensor_to_level
from generation.latent_sampling import sample_random_latent
from config import DEVICE, LATENT_DIM, GENERATED_LEVEL_DIR, NUM_GENERATED_LEVELS
from utils.visualization import save_rendered_level_string
from validation.playability import is_playable

def find_valid_positions(grid):
    """
    Find position to stand:
        _ The current tile is empty
        _ The below tile is ground
    """

    valid = []
    height = len(grid)
    width = len(grid[0])

    for y in range(height - 1):
        for x in range(width):
            current = grid[y][x]
            below = grid[y + 1][x]

            if current == "." and below == "X":
                valid.append((y, x))

    return valid


def fix_level(level_str):
    lines = level_str.split("\n")

    grid = []
    
    # remove old P/G
    for line in lines:
        line = line.replace("P", ".")
        line = line.replace("G", ".")
        grid.append(list(line))

    valid_positions = find_valid_positions(grid)

    if len(valid_positions) < 2:
        return level_str

    # ======================================
    # Split left/right candidates
    # ======================================

    width = len(grid[0])

    left_candidates = [pos for pos in valid_positions if pos[1] < width // 3]
    right_candidates = [pos for pos in valid_positions if pos[1] > (width * 2) // 3]

    if not left_candidates or not right_candidates:
        return level_str

    # ======================================
    # Random spawn/goal
    # ======================================

    py, px = random.choice(left_candidates)
    gy, gx = random.choice(right_candidates)

    grid[py][px] = "P"
    grid[gy][gx] = "G"

    final_lines = ["".join(row) for row in grid]
    return "\n".join(final_lines)

def save_level(level_str, filename):
    path = GENERATED_LEVEL_DIR / filename

    with open(path, "w") as f:
        f.write(level_str)

    print(f"Saved level to: {path}")

def generate_level(model):
    with torch.no_grad():
        z = sample_random_latent(batch_size=1, latent_dim=LATENT_DIM, device=DEVICE)
        generated = model.decode(z)
        generated = F.softmax(generated, dim=1)
        level = tensor_to_level(generated[0])
        # level = fix_level(level)
        return level

def main():
    model = VAE().to(DEVICE)
    model.load_state_dict(torch.load("outputs/checkpoints/vae.pt", map_location=DEVICE))

    model.eval()
    
    for i in range(NUM_GENERATED_LEVELS):
        level = generate_level(model)
        print("\n")
        print("=" * 50)
        print(f"LEVEL {i+1}")
        print("=" * 50)
        print(level)
        playable, reason = is_playable(level, debug=True)
        if not playable: print(reason)
        save_level(level, f"generated_{i+1:04d}.txt")
        save_rendered_level_string(level, f"generated_{i+1:04d}.png")

if __name__ == "__main__":
    main()
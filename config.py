from pathlib import Path
import torch

# =========================================================
# Device
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# Dataset
# =========================================================

LEVEL_HEIGHT = 16
LEVEL_WIDTH = 64
NUM_TILE_TYPES = 6

TILE_MAPPING = {
    ".": 0,
    "X": 1,
    "C": 2,
    "E": 3,
    "P": 4,
    "G": 5,
}

TILE_WEIGHTS = torch.tensor([
    1.0,     # .
    2.0,   # X
    200.0,   # C
    200.0,   # E
    500.0,   # P
    500.0,   # G
])

IDX_TO_TILE = {v: k for k, v in TILE_MAPPING.items()}

# =========================================================
# Model
# =========================================================

LATENT_DIM = 32
INPUT_CHANNELS = NUM_TILE_TYPES

# =========================================================
# Training
# =========================================================

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
BETA = 0.001

# =========================================================
# Generation
# =========================================================

NUM_GENERATED_LEVELS = 10

# =========================================================
# Paths
# =========================================================

ROOT_DIR = Path(".")
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
GENERATED_LEVEL_DIR = OUTPUT_DIR / "generated_levels"

# =========================================================
# Create directories automatically
# =========================================================

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
GENERATED_LEVEL_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# Playability Validation
# =========================================================

SOLID_TILES = {"X"}
WALKABLE_TILES = {
    ".",
    "C",
    "P",
    "G",
}
GRAVITY = 1
MAX_FALL_SPEED = 3
MOVE_SPEED = 1
JUMP_VELOCITY = -3
AIR_ACCEL = 1
MAX_AIR_SPEED = 2
MAX_COINS = 10

# =========================================================
# Visualization
# =========================================================

ASSET_DIR = Path("assets/tiles")
SAVE_DIR = Path("outputs/visualizations")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
TILE_SIZE = 32
from collections import deque
from config import SOLID_TILES, WALKABLE_TILES, GRAVITY, MAX_FALL_SPEED, MOVE_SPEED, JUMP_VELOCITY, AIR_ACCEL, MAX_AIR_SPEED, MAX_COINS

# ========================================
# Utils
# ========================================

def load_level(level_str):
    return [list(line) for line in level_str.split("\n")]

def find_tile(grid, target):
    for y, row in enumerate(grid):
        for x, tile in enumerate(row):
            if tile == target:
                return (y, x)

    return None

def in_bounds(grid, y, x):
    return (0 <= y < len(grid) and 0 <= x < len(grid[0]))

def is_walkable(grid, y, x):
    if not in_bounds(grid, y, x): return False
    return grid[y][x] in WALKABLE_TILES


def is_grounded(grid, y, x):
    below_y = y + 1
    if not in_bounds(grid, below_y, x): return False
    return (grid[below_y][x] in SOLID_TILES)

# ========================================
# Collision
# ========================================

def move_axis(grid, y, x, dy, dx):

    # ========================================
    # Vertical
    # ========================================

    vy = dy
    step_y = 1 if dy > 0 else -1
    for _ in range(abs(dy)):
        ny = y + step_y
        if not in_bounds(grid, ny, x):
            vy = 0
            break

        if grid[ny][x] in SOLID_TILES:
            vy = 0
            break

        y = ny

    # ========================================
    # Horizontal
    # ========================================

    vx = dx
    step_x = 1 if dx > 0 else -1
    for _ in range(abs(dx)):
        nx = x + step_x
        if not in_bounds(grid, y, nx):
            vx = 0
            break

        if grid[y][nx] in SOLID_TILES:
            vx = 0
            break

        x = nx

    return y, x, vx, vy

# ========================================
# Physics
# ========================================

def apply_physics(grid, y, x, vx, vy):
    # gravity only when airborne or jumping
    if not is_grounded(grid, y, x) or vy < 0:
        vy += GRAVITY

    # clamp fall speed
    vy = min(vy, MAX_FALL_SPEED)

    # predicted movement
    dx = vx
    dy = vy

    # collision-safe movement
    new_y, new_x, vx, vy = move_axis(grid, y, x, dy, dx)
    return (new_y, new_x, vx, vy)

# ========================================
# State Transitions
# ========================================

def get_neighbors(grid, node):
    y, x, vx, vy = node
    neighbors = []
    grounded = is_grounded(grid, y, x)

    if grounded:
        neighbors.append(apply_physics(grid, y, x, 0, vy))
        neighbors.append(apply_physics(grid, y, x, -MOVE_SPEED, vy))
        neighbors.append(apply_physics(grid, y, x, MOVE_SPEED, vy))

        # jump
        if vy == 0:
            jump_vy = JUMP_VELOCITY
            neighbors.append(apply_physics(grid, y, x, -MOVE_SPEED, jump_vy))
            neighbors.append(apply_physics(grid, y, x, 0, jump_vy))
            neighbors.append(apply_physics(grid, y, x, MOVE_SPEED, jump_vy))
        
    else:
        neighbors.append(apply_physics(grid, y, x, vx, vy))
        
        if vx > -MAX_AIR_SPEED:
            new_vx = vx
            if vx > 0: new_vx = vx - AIR_ACCEL
            neighbors.append(apply_physics(grid, y, x, new_vx, vy))
        
        if vx < MAX_AIR_SPEED:
            new_vx = vx
            if vx < 0: new_vx = vx + AIR_ACCEL
            neighbors.append(apply_physics(grid, y, x, new_vx, vy))

    # remove duplicates
    neighbors = list(set(neighbors))

    # remove self loops
    neighbors = [n for n in neighbors if n != node]
    return neighbors

# ========================================
# BFS
# ========================================

def bfs_platformer(grid, start, goal, max_visited=50000):
    start_node = (start[0], start[1], 0, 0)
    queue = deque([start_node])
    visited = set([start_node])
    parent = {}
    while queue:
        current = queue.popleft()
        cy, cx, _, _ = current

        # goal reached
        if (cy, cx) == goal:
            path = []
            node = current
            while node in parent:
                path.append(node)
                node = parent[node]

            path.append(start_node)
            path.reverse()

            return True, path

        # search guard
        if len(visited) > max_visited: return False, []

        neighbors = get_neighbors(grid, current)
        for neighbor in neighbors:
            if neighbor in visited: continue
            visited.add(neighbor)
            parent[neighbor] = current
            queue.append(neighbor)

    return False, []

# ========================================
# Overlay
# ========================================

def overlay_path(level_str, path):
    grid = [list(line) for line in level_str.split("\n")]
    for i in range(1, len(path)):
        py, px, _, _ = path[i - 1]
        cy, cx, _, _ = path[i]
        original = grid[cy][cx]
        if original in ["P", "G"]: continue
        dy = cy - py

        # jump
        if dy < 0: marker = "J"

        # fall
        elif dy > 0: marker = "F"

        # walk
        else: marker = "*"

        grid[cy][cx] = marker

    return "\n".join("".join(row) for row in grid)

# ========================================
# Main Validation
# ========================================

def is_playable(level_str, debug=False):
    grid = load_level(level_str)
    player = find_tile(grid, "P")
    goal = find_tile(grid, "G")

    if player is None: return False, "Invalid level: Missing player!"
    if goal is None: return False, "Invalid level: Missing goal!"

    reachable, path = bfs_platformer(grid, player, goal)
    if not reachable: return False, "Invalid level: No path from Player to Goal!"
    if debug:
        print("\nPATH FOUND:\n")
        print(overlay_path(level_str, path))

    return True, "Playable!"
from collections import deque
from config import SOLID_TILES, WALKABLE_TILES, MAX_JUMP_DISTANCE, MAX_JUMP_HEIGHT

def load_level(level_str):
    lines = level_str.split("\n")
    return [list(line) for line in lines]

def find_tile(grid, target):
    for y, row in enumerate(grid):
        for x, tile in enumerate(row):
            if tile == target: return (y, x)

    return None

def is_standable(grid, y, x):
    height = len(grid)
    width = len(grid[0])

    if (y < 0 or y >= height or x < 0 or x >= width): return False
    if y + 1 >= height: return False

    current = grid[y][x]
    below = grid[y + 1][x]

    return current in WALKABLE_TILES and below in SOLID_TILES

def get_neighbors(grid, y, x):
    neighbors = []
    
    # Walk
    for dx in [-1, 1]:
        nx = x + dx
        if is_standable(grid, y, nx):
            neighbors.append((y, nx))

    # Jump
    for dy in range(1, MAX_JUMP_HEIGHT + 1):
        jump_y = y - dy
        for dx in range(-MAX_JUMP_DISTANCE, MAX_JUMP_DISTANCE + 1):
            jump_x = x + dx
            if is_standable(grid, jump_y, jump_x):
                neighbors.append((jump_y, jump_x))

    # Fall
    fall_y = y
    while fall_y + 1 < len(grid):
        if is_standable(grid, fall_y + 1, x):
            neighbors.append((fall_y + 1, x))
            break

        # blocked
        below = grid[fall_y + 1][x]
        if below in SOLID_TILES: break
        fall_y += 1

    return neighbors

def bfs_platformer(grid, start, goal):
    queue = deque([start])
    visited = set()
    visited.add(start)

    while queue:
        current = queue.popleft()
        if current == goal: return True

        cy, cx = current
        neighbors = get_neighbors(grid, cy, cx)
        for neighbor in neighbors:
            if neighbor in visited: continue
            visited.add(neighbor)
            queue.append(neighbor)

    return False

def is_playable(level_str):
    grid = load_level(level_str)
    player = find_tile(grid, "P")
    goal = find_tile(grid, "G")

    # missing player/goal
    if player is None or goal is None:
        return False

    py, px = player
    gy, gx = goal

    # invalid positions
    if not is_standable(grid, py, px): return False
    if not is_standable(grid, gy, gx): return False

    # pathfinding
    reachable = bfs_platformer(grid, player, goal)

    return reachable
import math 

# Weights obtained through linear regression in train_heuristic.py.
# Order: Manhattan distance, Euclidean distance, obstacle density.
LEARNED_WEIGHTS = (
    0.41137083493230814,
    0.826845014318705,
    1.6437221098697623
)


def manhattan(start,goal):
    distance = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    return distance 

def euclidean(start, goal):
    distance= math.sqrt((start[0] - goal[0])**2 +(start[1] - goal[1])**2)
    return distance

def relaxed(start, goal):
    # Optimal path length when obstacles are ignored (same as manhattan distance)
    return abs(start[0] - goal[0]) + abs(start[1] - goal[1])


def obstacle_density(grid, position):
    """
    Calculate the obstacle density around a given position in the grid.
    returns the ratio of blocked neighboring cells to total neighboring cells.
    This is used to adjust the custom heuristic based on the local environment.
    """
    rows, cols = len(grid), len(grid[0])
    r, c = position

    blocked = 0
    total = 0

    directions = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    for dr, dc in directions:
        nr = r + dr 
        nc = c + dc

        if 0 <= nr < rows and 0 <= nc < cols: #update total and blocked counts only for valid neighbors
            total += 1
            if grid[nr][nc] == 1:
                blocked += 1
    if total == 0:
        return 0
    return blocked / total


def custom(start, goal, grid, penalty=2.0):
    """
    AI disclosure: ChatGPT was used to assist with the design of this heuristic.
    Custom heuristic that combines the Manhattan distance with a penalty based on the local obstacle density.
    The penalty is multiplied by the obstacle density to discourage paths through dense obstacle areas.
    """
    if start == goal:
        return 0

    distance = manhattan(start, goal)

    density = obstacle_density(grid, start)

    return distance + penalty * density


def learned(start, goal, grid, weights=LEARNED_WEIGHTS):
    """
    AI disclosure: ChatGPT was used to assist with the design of this heuristic.

    Learned heuristic that combines Manhattan distance, Euclidean distance, and obstacle density 
    using weights that can be adjusted based on training or empirical results.

    The weights are provided as a tuple (w1, w2, w3) corresponding to the importance of each component in the heuristic calculation.
    """

    if start == goal:
        return 0

    w1, w2, w3 = weights

    distance_m = manhattan(start, goal)

    distance_e = euclidean(start, goal)

    density = obstacle_density(grid, start)

    return (w1 * distance_m + w2 * distance_e + w3 * density)


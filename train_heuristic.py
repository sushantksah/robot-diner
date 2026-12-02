import random
import numpy as np
from collections import deque
from heuristics import manhattan, euclidean, obstacle_density
"""
This module trains the learned heuristic using linear regression.

Random grids are generated with obstacles, and Breadth-First Search
(BFS) is used to calculate the actual shortest-path distance from
each reachable position to the goal.

Manhattan distance, Euclidean distance, and local obstacle density
are extracted as features for each position. These features and
their actual shortest-path distances are used to train three weights
using NumPy's least squares method.

The resulting weights are used by the learned heuristic in heuristics.py

The learned heuristic is not guaranteed to be admissible or
consistent, so these properties must be evaluated during testing.

"""

# BFS to compute shortest-path distances from all reachable positions to the goal
def bfs_distances(grid, goal):
    rows, cols = len(grid), len(grid[0])

    queue = deque([goal])
    distances = {goal: 0}

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    while queue:
        current = queue.popleft()

        for dr, dc in directions:
            neighbor = (
                current[0] + dr,
                current[1] + dc
            )

            r, c = neighbor

            if not (0 <= r < rows and 0 <= c < cols):
                continue

            if grid[r][c] == 1:
                continue

            if neighbor in distances:
                continue

            distances[neighbor] = distances[current] + 1
            queue.append(neighbor)

    return distances

#generates a random grid with specified dimensions and obstacle probability
def generate_grid(rows=10, cols=10, obstacle_probability=0.2):
    grid = []
    for r in range(rows):
        row = []

        for c in range(cols):
            if random.random() < obstacle_probability:
                row.append(1)
            else:
                row.append(0)

        grid.append(row)
    return grid

#generates training data for the learned heuristic by creating random grids, selecting random goals, and calculating features and targets based on BFS distances.
def generate_training_data(num_grids=100):
    features = []
    targets = []

    for i in range(num_grids):
        grid = generate_grid()

        rows, cols = len(grid), len(grid[0])

        goal = (
            random.randrange(rows),
            random.randrange(cols)
        )

        # Make sure the goal is not an obstacle
        grid[goal[0]][goal[1]] = 0

        distances = bfs_distances(grid, goal)

        for position, distance in distances.items():

            if position == goal:
                continue

            m = manhattan(position, goal)
            e = euclidean(position, goal)
            d = obstacle_density(grid, position)

            features.append([m, e, d])
            targets.append(distance)

    return np.array(features), np.array(targets)

def train_weights():
    random.seed(42)

    X, y = generate_training_data()

    weights, _, _, _ = np.linalg.lstsq(
        X, y, rcond=None
    )

    return weights


if __name__ == "__main__":
    weights = train_weights()

    print("Training complete!")
    print("Learned weights:")

    print("Manhattan weight:", weights[0])
    print("Euclidean weight:", weights[1])
    print("Obstacle density weight:", weights[2])


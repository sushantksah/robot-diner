from heuristics import manhattan, euclidean, relaxed, custom, learned
from train_heuristic import bfs_distances


grid = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0]
]

goal = (4, 4)

HEURISTICS = {
    "Manhattan": manhattan,
    "Euclidean": euclidean,
    "Relaxed": relaxed,
    "Custom": lambda s, g: custom(s, g, grid),
    "Learned": lambda s, g: learned(s, g, grid)
}


#Test Admissibility
def test_admissibility(heuristic):
    """
    Tests the admissibility of a given heuristic
    Checks if the estimated cost from a node to the goal is <= the actual cost from that node to the goal.
    """
    distances = bfs_distances(grid, goal)
    violations = 0

    for position, actual_distance in distances.items():

        estimated_distance = heuristic(position, goal)

        if estimated_distance > actual_distance + 1e-9:
            violations += 1

    return violations



def test_consistency(heuristic):
    """
    Tests the consistency of a given heuristic
    Checks if the estimated cost from a node to the goal is <= the cost 
    from that node to its neighbor + estimated cost from the neighbor to the goal.

    """
    rows, cols = len(grid), len(grid[0])
    violations = 0

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    for r in range(rows):
        for c in range(cols):

            if grid[r][c] == 1:
                continue

            current = (r, c)

            for dr, dc in directions:

                nr = r + dr
                nc = c + dc

                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue

                if grid[nr][nc] == 1:
                    continue

                neighbor = (nr, nc)

                current_h = heuristic(current, goal)
                neighbor_h = heuristic(neighbor, goal)

                if current_h > 1 + neighbor_h + 1e-9:
                    violations += 1

    return violations


#Testing Script
if __name__ == "__main__":

    for name, heuristic in HEURISTICS.items():

        admissibility = test_admissibility(heuristic)
        consistency = test_consistency(heuristic)

        print("\nHeuristic:", name)

        print("Admissibility violations:", admissibility)
        print("Consistency violations:", consistency)

        print("Admissible on test grid:", admissibility == 0)
        print("Consistent on test grid:", consistency == 0)
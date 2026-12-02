from pathfinding import ALGORITHMS, HEURISTICS, run_search
"""
This file tests each pathfinding algorithm with each heuristic on a small grid with obstacles.
"""

grid = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0]
]

start = (0, 0)
goal = (4, 4)


def valid_path(path):
    if not path:
        return False

    if path[0] != start or path[-1] != goal:
        return False

    for r, c in path:
        if not (0 <= r < len(grid) and 0 <= c < len(grid[0])):
            return False

        if grid[r][c] == 1:
            return False

    for i in range(len(path) - 1):
        r1, c1 = path[i]
        r2, c2 = path[i + 1]

        if abs(r1 - r2) + abs(c1 - c2) != 1:
            return False

    return True


def test_all():
    passed = 0
    failed = 0

    for algorithm in ALGORITHMS:
        for heuristic in HEURISTICS:

            print(f"Testing {algorithm} + {heuristic}", flush=True)

            try:
                path = run_search(
                    algorithm,
                    grid,
                    start,
                    goal,
                    HEURISTICS[heuristic]
                )

                if valid_path(path):
                    print(f"PASS - Path length: {len(path) - 1}")
                    passed += 1
                else:
                    print("FAIL - Invalid path")
                    failed += 1

            except Exception as e:
                print(f"FAIL - {e}")
                failed += 1

    print("\nTest Results")
    print("Passed:", passed)
    print("Failed:", failed)


if __name__ == "__main__":
    test_all()
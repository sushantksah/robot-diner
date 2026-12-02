from pathfinding import ALGORITHMS, HEURISTICS
from heuristics import custom, learned
import time

# hacky

grid = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0]
]

start = (0, 0)
goal = (4, 4)

def run_test(algo_name, algorithm, heuristic):
    """
    Runs a single test of the given algorithm and heuristic on the predefined grid.
    Returns the path found and the statistics collected during the search.
    """
    if heuristic == custom:
        heuristic = lambda s, g: custom(s, g, grid)

    elif heuristic == learned:
        heuristic = lambda s, g: learned(s, g, grid)

    start_time = time.perf_counter()

    if algo_name == "Weighted A*":
        path, stats = algorithm(
            grid, start, goal, heuristic,
            weight=1.5,
            return_stats=True
        )

    elif algo_name == "SMA*":
        path, stats = algorithm(
            grid, start, goal, heuristic,
            max_memory=50,
            return_stats=True
        )
    elif algo_name == "Generative AI":
        path, stats = algorithm(
            grid, start, goal, "Gemini",
        )

    else:
        path, stats = algorithm(
            grid, start, goal, heuristic,
            return_stats=True
        )

    end_time = time.perf_counter()

    stats["runtime_ms"] = (end_time - start_time) * 1000

    return path, stats


#Loops through all 20 algiithm-heuristic combinations and runs the test for each, printing the results

if __name__ == "__main__":

    total = 0
    successful = 0

    for algo_name, algorithm in ALGORITHMS.items():

        for heuristic_name, heuristic in HEURISTICS.items():

            total += 1

            path, stats = run_test(
                algo_name, algorithm, heuristic
            )

            print("\nAlgorithm:", algo_name)
            print("Heuristic:", heuristic_name)

            if path is not None:
                successful += 1
                print("Path found: Yes")
                print("Optimal path:", stats["depth"] == 8)
            else:
                print("Path found: No")

            for name, value in stats.items():

                if isinstance(value, float):
                    print(name, ":", round(value, 4))
                else:
                    print(name, ":", value)

    print("\nFinal Results")
    print("Total combinations:", total)
    print("Successful:", successful)
    print("Unsuccessful:", total - successful)
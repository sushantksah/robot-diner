from algorithms.astar import astar
from algorithms.gbfs import gbfs
from algorithms.weighted_astar import weighted_astar
from algorithms.smastar import smastar

from heuristics import manhattan

grid = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0]
]

start = (0, 0)
goal = (4, 4)

if __name__ == "__main__":
# A* testing 
    path, stats = astar(
        grid, start, goal, manhattan,
        return_stats=True
    )

    print("Algorithm: A*")
    print("Heuristic: Manhattan")
    print("Path:", path)

    for name, value in stats.items():
        print(name, ":", value)

    # Verify backward compatibility
    assert astar(grid, start, goal, manhattan) == path

    # Verify statistics
    assert path is not None
    assert stats["depth"] == 8
    assert stats["nodes_generated"] >= stats["depth"]
    assert stats["nodes_expanded"] > 0
    assert stats["effective_branching_factor"] >= 1

    print("All statistics tests passed!")

#GBFS Testing
    path, stats = gbfs(
        grid, start, goal, manhattan,
        return_stats=True
    )

    print("\nAlgorithm: GBFS")
    print("Heuristic: Manhattan")
    print("Path:", path)

    for name, value in stats.items():
        print(name, ":", value)

    assert path is not None
    assert gbfs(grid, start, goal, manhattan) == path
    assert stats["depth"] == len(path) - 1
    assert stats["nodes_generated"] >= stats["depth"]
    assert stats["nodes_expanded"] > 0
    assert stats["effective_branching_factor"] >= 1

    print("GBFS statistics tests passed!")

#Weighted A* Testing
    path, stats = weighted_astar(
        grid, start, goal, manhattan,
        weight=1.5,
        return_stats=True
    )

    print("\nAlgorithm: Weighted A*")
    print("Heuristic: Manhattan")
    print("Weight: 1.5")
    print("Path:", path)

    for name, value in stats.items():
        print(name, ":", value)

    assert path is not None
    assert weighted_astar(grid, start, goal, manhattan, 1.5) == path
    assert stats["depth"] == len(path) - 1
    assert stats["nodes_generated"] >= stats["depth"]
    assert stats["nodes_expanded"] > 0
    assert stats["effective_branching_factor"] >= 1
    print("Weighted A* statistics tests passed!")

#SMA* Testing
    path, stats = smastar(
        grid, start, goal, manhattan,
        max_memory=50,
        return_stats=True
    )

    print("\nAlgorithm: SMA*")
    print("Heuristic: Manhattan")
    print("Memory limit: 50")
    print("Path:", path)

    for name, value in stats.items():
        print(name, ":", value)

    assert path is not None
    assert smastar(grid, start, goal, manhattan, 50) == path
    assert stats["depth"] == len(path) - 1
    assert stats["nodes_generated"] >= stats["depth"]
    assert stats["nodes_expanded"] > 0
    assert stats["effective_branching_factor"] >= 1
    assert stats["nodes_evicted"] >= 0

    print("SMA* statistics tests passed!")
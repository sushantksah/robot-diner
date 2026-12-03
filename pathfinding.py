"""
Shared pathfinding interface for the restaurant robot simulation.

Provides access to all search algorithms and heuristics through a common interface 
"""

from algorithms.astar import astar
from algorithms.gbfs import gbfs
from algorithms.weighted_astar import weighted_astar
from algorithms.smastar import smastar
from heuristics import manhattan, euclidean, relaxed, custom, learned


def _run_genai(grid, start, goal, *args, **kwargs):
    from algorithms.genai import genai_path
    return genai_path(grid, start, goal, *args, **kwargs)


ALGORITHMS = {
    "A*": astar,
    "Greedy": gbfs,
    "Weighted A*": weighted_astar,
    "SMA*": smastar,
    "Generative AI": _run_genai
}

HEURISTICS = {
    "Manhattan": manhattan,
    "Euclidean": euclidean,
    "Relaxed": relaxed,
    "Custom": custom,
    "Learned": learned,
}


def run_search(algo_name, grid, start, goal, heuristic, weight=1.5, max_memory=50):
    """
    This function serves as a unified interface to run different pathfinding 
    algorithms with various heuristics.

    Parameters:
    - algo_name: A string representing the name of the algorithm to use.
    - grid: 2D list where 0 = free and 1 = obstacle
    - start: starting position (row, col)
    - goal: rendezvous point(row, col)
    - heuristic: function 
    - weight: heuristic weight between 1 and 2 
    - max_memory: An integer representing the maximum number of nodes to keep in memory (for SMA*).

    Returns:
    - Returns a list of tuples representing the path from start to goal
    - Returns None if no path is found or if the memory limit is exceeded.

    This function can be called as follows:
    path = run_search( "A*", grid, start, goal, HEURISTICS["Manhattan"])

    """
    fn = ALGORITHMS[algo_name]

    # Adapt heuristics that require the grid
    if heuristic == custom:
        heuristic = lambda s, g: custom(s, g, grid)

    elif heuristic == learned:
        heuristic = lambda s, g: learned(s, g, grid)

    # Call the selected algorithm
    if algo_name == "Weighted A*":
        result = fn(grid, start, goal, heuristic, weight)

    elif algo_name == "SMA*":
        result = fn(grid, start, goal, heuristic, max_memory)

    elif algo_name == "Generative AI":
        result = fn(grid, start, goal, "Gemini") # create ui for this later?

    else:
        result = fn(grid, start, goal, heuristic)

    return getattr(result, "path", result)





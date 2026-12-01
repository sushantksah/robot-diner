"""
Tests for the environment parser, the restaurant maps and the placeholder simulation.

Run from the repo root:
    python -m pytest tests -q
    python tests/test_environment.py

The most important test is the first one: the handout's own example file must
parse to exactly the coordinates the handout describes. If the Cartesian ->
(row, col) conversion were wrong, THAT test would catch it.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from environment import (Environment, MapFormatError, generate_random,
                         load_environment, parse_environment, reachable_from)
from restaurant import HANDOUT_EXAMPLE, make_restaurant
from simulation import ALGORITHMS, HEURISTICS, BasicSimulation


def _raises(text, fragment=""):
    try:
        parse_environment(text)
    except MapFormatError as e:
        assert fragment in str(e), f"'{fragment}' not in error: {e}"
        return
    raise AssertionError("expected MapFormatError")


def test_handout_example_parses_correctly():
    env = parse_environment(HANDOUT_EXAMPLE)
    assert (env.rows, env.cols) == (8, 10)
    assert env.num_robots == 2
    # Cartesian (2,1) -> row = 8-1-1 = 6, col 2 ;  (8,2) -> row 5, col 8 ;  R (4,7) -> row 0, col 4
    assert env.robot_starts == [(6, 2), (5, 8)]
    assert env.rendezvous == (0, 4)
    # Top line of the file is row 0
    assert env.grid[0] == [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    assert env.grid[7] == [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
    # All the cells the handout names are free
    assert all(env.is_free(p) for p in env.robot_starts + [env.rendezvous])


def test_cartesian_conversion_round_trip():
    env = parse_environment(HANDOUT_EXAMPLE)
    for x, y in [(0, 0), (9, 0), (0, 7), (4, 7), (2, 1)]:
        assert env.to_cartesian(env.from_cartesian(x, y)) == (x, y)
    assert env.from_cartesian(4, 7) == (0, 4)


def test_text_round_trip():
    for env in (parse_environment(HANDOUT_EXAMPLE), make_restaurant(15, 25)):
        again = parse_environment(env.to_text())
        assert again.grid == env.grid
        assert again.robot_starts == env.robot_starts
        assert again.rendezvous == env.rendezvous


def test_spaces_between_grid_cells_allowed():
    text = "2 3\n1\n0 0\n2 1\n0 1 0\n0 0 0\n"
    env = parse_environment(text)
    assert env.grid == [[0, 1, 0], [0, 0, 0]]
    assert env.robot_starts == [(1, 0)] and env.rendezvous == (0, 2)


def test_bad_files_give_clear_errors():
    _raises("", "too short")
    _raises("2 2\n1\n0 0\n1 1\n00\n", "expected")                 # missing a grid line
    _raises("2 2\n1\n0 0\n1 1\n00\n0x\n", "other than 0/1")
    _raises("2 2\n1\n0 0\n1 1\n01\n00\n", "rendezvous")           # R=(1,1) lands on the obstacle in the top row
    _raises("2 2\n1\n1 1\n0 0\n01\n00\n", "robot 1 start")        # robot start on an obstacle
    _raises("2 2\n2\n0 0\n0 0\n1 1\n00\n00\n", "different positions")
    _raises("2 2\n1\n5 5\n1 1\n00\n00\n", "outside")               # start outside the map
    _raises("2 2\n1\na b\n1 1\n00\n00\n", "not a number")


def test_with_robots_trims_starts():
    env = make_restaurant(15, 25, 4)
    for n in (1, 2, 3, 4):
        assert env.with_robots(n).robot_starts == env.robot_starts[:n]
    try:
        env.with_robots(5)
        assert False
    except ValueError:
        pass


def test_shipped_map_files_load_and_are_solvable():
    maps_dir = os.path.join(os.path.dirname(__file__), "..", "maps")
    names = ["example", "restaurant_small", "restaurant", "restaurant_large"]
    for name in names:
        env = load_environment(os.path.join(maps_dir, name + ".txt"))
        reach = reachable_from(env.grid, env.rendezvous)
        assert all(s in reach for s in env.robot_starts), name


def test_restaurant_solvable_at_many_sizes():
    for rows in (13, 15, 20, 25, 31):
        for cols in (20, 25, 40, 51):
            env = make_restaurant(rows, cols)
            assert env.num_robots == 4
            reach = reachable_from(env.grid, env.rendezvous)
            assert all(s in reach for s in env.robot_starts), (rows, cols)
            # no floor pocket the robots could never reach
            free = sum(1 for r in env.grid for v in r if v == 0)
            assert free == len(reach)


def test_random_generator_is_solvable_and_reproducible():
    for density in (0.1, 0.25, 0.4):
        for seed in range(10):
            env = generate_random(15, 15, density, 3, seed=seed)
            reach = reachable_from(env.grid, env.rendezvous)
            assert all(s in reach for s in env.robot_starts)
    a = generate_random(12, 12, 0.3, 2, seed=7)
    b = generate_random(12, 12, 0.3, 2, seed=7)
    assert a.grid == b.grid and a.robot_starts == b.robot_starts


def test_simulation_all_robots_arrive_every_algorithm():
    # Runs the real algorithms from algorithms/ on the shipped restaurant map.
    base = make_restaurant(15, 25)
    for algo in ALGORITHMS:
        for h in HEURISTICS:
            for n in (1, 2, 3, 4):
                sim = BasicSimulation(base.with_robots(n), algo, h, 1.5)
                for _ in range(400):
                    sim.step()
                assert sim.done, (algo, h, n, sim.stats)
                assert not sim.stalled


def test_simulation_never_puts_two_robots_on_one_cell():
    sim = BasicSimulation(make_restaurant(15, 25), "A*", "Manhattan")
    goal = sim.env.rendezvous
    for _ in range(300):
        sim.step()
        cells = [r.pos for r in sim.robots if not r.arrived]
        assert len(cells) == len(set(cells))          # no two on the same cell
        assert all(sim.env.grid[r][c] == 0 for r, c in cells)  # never inside a wall
        if sim.done:
            break
    assert sim.done and all(r.pos == goal for r in sim.robots)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)} tests passed")

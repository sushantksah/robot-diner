"""
environment_experiments.py -- experiments behind report sections 4.2 and 4.3.

INTUITION
---------
The report asks two questions we can answer with numbers:

  4.3 Environment complexity: what happens to the robots when the world gets
      BIGGER (map size), MESSIER (obstacle density) or MORE CROWDED (1-4 robots)?

  4.2 Collaborative communication: does letting robots share what they see
      actually help them? What does it cost in messages?

The approach is simple: change ONE thing at a time, keep everything else fixed
(A* + Manhattan, sensor radius 2), run the cooperative simulation, and write
every measurement to a CSV so the report can quote exact numbers.

Everything is deterministic: restaurant maps never change, and random maps use
fixed seeds, so anyone who runs this script gets the same numbers (except
planning time in milliseconds, which depends on the computer).

HOW TO RUN (from the repo root):
    python environment_experiments.py            # runs everything, writes results/
    python environment_experiments.py --no-plots # CSV files only (no matplotlib)

OUTPUT
    results/size.csv        4.3  map size              (4 robots, sharing on)
    results/density.csv     4.3  obstacle density      (random maps, 4 robots)
    results/robots.csv      4.3  number of robots      (1-4 robots)
    results/sharing.csv     4.2  sharing on vs off     (restaurants + random maps)
    results/sensor.csv      4.2  sensor radius x sharing
    results/*.png           charts for the report
"""

import csv
import os
import statistics
import sys

from algorithms.astar import astar
from cooperative_simulation import CooperativeSimulation
from environment import generate_random, load_environment
from heuristics import manhattan
from restaurant import make_restaurant

# ---- settings shared by every experiment ------------------------------------
ALGORITHM = "A*"        # the baseline planner (optimal with an admissible heuristic)
HEURISTIC = "Manhattan"
SENSOR_RADIUS = 2       # how far each robot can see (Manhattan distance)
MAX_TICKS = 3000        # safety limit so a stuck run cannot loop forever
RANDOM_SEEDS = range(20)  # 20 different random maps per setting
OUT_DIR = "results"


# ---- helpers --------------------------------------------------------------------
def run_cooperative(env, share=True, radius=SENSOR_RADIUS):
    """
    Run ONE cooperative simulation to the end and return its measurements.

    status says how it ended: "done" (all robots reached the rendezvous),
    "stalled" (nobody could move for 12 ticks) or "limit" (hit MAX_TICKS).
    """
    sim = CooperativeSimulation(env, ALGORITHM, HEURISTIC, 1.5, radius, share)
    for _ in range(MAX_TICKS):
        sim.step()
        if sim.done or sim.stalled:
            break
    m = dict(sim.metrics)
    m.pop("path_costs")  # per-robot dict; we only need the totals here
    m["status"] = "done" if sim.done else "stalled" if sim.stalled else "limit"
    m["total_cells"] = env.rows * env.cols
    m["known_fraction"] = round(m["known_cells"] / m["total_cells"], 3)
    return m


def full_knowledge_search(env):
    """
    The 'ideal' single-robot case: robot 1 knows the WHOLE map and plans once.
    Gives the search effort for that map: nodes expanded, effective branching
    factor and the detour factor (path length / straight-line Manhattan distance;
    1.0 = no detour, higher = obstacles force the robot to walk around).
    """
    start, goal = env.robot_starts[0], env.rendezvous
    path, stats = astar(env.copy_grid(), start, goal, manhattan, return_stats=True)
    straight = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    return {
        "path_cost": stats["depth"],
        "nodes_expanded": stats["nodes_expanded"],
        "nodes_generated": stats["nodes_generated"],
        "ebf": round(stats["effective_branching_factor"], 3),
        "detour": round(stats["depth"] / straight, 3) if straight else 1.0,
    }


# The three named restaurant sizes ship as files in maps/. We load THOSE files (not
# make_restaurant) so the numbers match what the team measured and showed on the
# slides: the shipped 25x40 file has its rendezvous point on a different row than
# make_restaurant(25, 40) would give. Other sizes are generated.
SHIPPED_MAPS = {(13, 20): "restaurant_small", (15, 25): "restaurant", (25, 40): "restaurant_large"}


def restaurant_map(rows, cols):
    """The shipped map file for this size if there is one, else a generated restaurant."""
    if (rows, cols) in SHIPPED_MAPS:
        return load_environment(os.path.join("maps", SHIPPED_MAPS[(rows, cols)] + ".txt"))
    return make_restaurant(rows, cols, 4)


def write_csv(name, rows):
    """Save a list of dicts as results/<name>.csv (columns = keys of the first row)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name + ".csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def mean(values):
    return round(statistics.mean(values), 2) if values else None


# ---- 4.3  environment complexity ------------------------------------------------
def experiment_size():
    """Bigger restaurants, always 4 robots with map sharing on."""
    rows = []
    for r, c in [(13, 20), (15, 25), (20, 30), (25, 40), (31, 51)]:
        env = restaurant_map(r, c)
        row = {"map": f"{r}x{c}", "cells": r * c,
               "obstacle_density": round(env.obstacle_density(), 3)}
        row.update(full_knowledge_search(env))
        row.update(run_cooperative(env))
        rows.append(row)
    return rows


def experiment_density():
    """
    Same 20x30 size, more and more random obstacles.
    generate_random guarantees every robot CAN reach the rendezvous point, so a
    run that does not finish is a coordination/planning failure, not a bad map.
    """
    rows = []
    for density in [0.05, 0.15, 0.25, 0.35]:
        for seed in RANDOM_SEEDS:
            env = generate_random(20, 30, density, 4, seed=seed)
            row = {"density": density, "seed": seed,
                   "actual_density": round(env.obstacle_density(), 3)}
            row.update(full_knowledge_search(env))
            row.update(run_cooperative(env))
            rows.append(row)
    return rows


def experiment_robots():
    """1 to 4 robots on three restaurant sizes (sharing on)."""
    rows = []
    for r, c in [(13, 20), (15, 25), (25, 40)]:
        base = restaurant_map(r, c)
        for n in (1, 2, 3, 4):
            row = {"map": f"{r}x{c}", "robots": n}
            row.update(run_cooperative(base.with_robots(n)))
            rows.append(row)
    return rows


# ---- 4.2  collaborative communication -------------------------------------------
def experiment_sharing():
    """
    Sharing ON vs OFF, everything else identical.
    (a) the three restaurant maps with 2, 3 and 4 robots
    (b) 20 random maps at two densities with 4 robots (a fairer test than a few
        hand-built maps, because it averages over many different layouts)
    """
    rows = []
    for r, c in [(13, 20), (15, 25), (25, 40)]:
        base = restaurant_map(r, c)
        for n in (2, 3, 4):
            for share in (True, False):
                row = {"group": "restaurant", "map": f"{r}x{c}", "robots": n,
                       "seed": "", "sharing": share}
                row.update(run_cooperative(base.with_robots(n), share))
                rows.append(row)
    for density in (0.10, 0.25):
        for seed in RANDOM_SEEDS:
            env = generate_random(20, 30, density, 4, seed=seed)
            for share in (True, False):
                row = {"group": "random", "map": f"20x30 d={density}", "robots": 4,
                       "seed": seed, "sharing": share}
                row.update(run_cooperative(env, share))
                rows.append(row)
    return rows


def experiment_sensor():
    """
    Does sharing matter more when robots see LESS? Sweep the sensor radius.
    A robot with a huge radius already sees nearly everything, so there is
    little left to share; a short-sighted robot should benefit more.
    Uses 20 random 20x30 maps (density 0.25) per setting, so one lucky or unlucky
    layout cannot decide the answer.
    """
    rows = []
    for radius in (1, 2, 3, 4, 6):
        for seed in RANDOM_SEEDS:
            env = generate_random(20, 30, 0.25, 4, seed=seed)
            for share in (True, False):
                row = {"radius": radius, "seed": seed, "sharing": share}
                row.update(run_cooperative(env, share, radius))
                rows.append(row)
    return rows


# ---- summaries printed to the screen (so you can read results without opening CSVs)
def summarize(size, density, robots, sharing, sensor):
    print("\n=== 4.3 MAP SIZE (4 robots) ===")
    for r in size:
        print(f"{r['map']:>6}  cells={r['cells']:4d}  A*-nodes={r['nodes_expanded']:4d}  "
              f"b*={r['ebf']:.2f}  path={r['path_cost']:3d}  ticks={r['ticks']:4d}  "
              f"waits={r['wait_ticks']:3d}  msgs={r['messages']:4d}  known={r['known_fraction']:.0%}  {r['status']}")

    print("\n=== 4.3 OBSTACLE DENSITY (random 20x30, 4 robots, 20 maps each) ===")
    for d in sorted({r["density"] for r in density}):
        g = [r for r in density if r["density"] == d]
        finished = [r for r in g if r["status"] == "done"]
        print(f"d={d:.2f}  finished {len(finished):2d}/{len(g)}  "
              f"A*-nodes={mean([r['nodes_expanded'] for r in g])}  "
              f"detour={mean([r['detour'] for r in g])}  "
              f"ticks={mean([r['ticks'] for r in finished])}  "
              f"waits={mean([r['wait_ticks'] for r in finished])}  "
              f"replans={mean([r['replans'] for r in finished])}")

    print("\n=== 4.3 NUMBER OF ROBOTS ===")
    for r in robots:
        print(f"{r['map']:>6} robots={r['robots']}  ticks={r['ticks']:4d}  "
              f"waits={r['wait_ticks']:3d}  msgs={r['messages']:4d}  {r['status']}")

    print("\n=== 4.2 SHARING ON vs OFF: restaurants (ticks) ===")
    for r in [x for x in sharing if x["group"] == "restaurant" and x["sharing"]]:
        off = next(x for x in sharing if x["group"] == "restaurant" and not x["sharing"]
                   and x["map"] == r["map"] and x["robots"] == r["robots"])
        verdict = "faster" if r["ticks"] < off["ticks"] else "slower" if r["ticks"] > off["ticks"] else "tie"
        print(f"{r['map']:>6} robots={r['robots']}  shared={r['ticks']:3d}  not shared={off['ticks']:3d}  "
              f"-> sharing {verdict}   (msgs={r['messages']}, cells={r['cells_shared']})")

    print("\n=== 4.2 SHARING ON vs OFF: random maps, mean over seeds ===")
    for m in sorted({x["map"] for x in sharing if x["group"] == "random"}):
        on = {x["seed"]: x for x in sharing if x["map"] == m and x["sharing"]}
        off = {x["seed"]: x for x in sharing if x["map"] == m and not x["sharing"]}
        both = [s for s in on if on[s]["status"] == "done" and off[s]["status"] == "done"]
        faster = sum(on[s]["ticks"] < off[s]["ticks"] for s in both)
        slower = sum(on[s]["ticks"] > off[s]["ticks"] for s in both)
        print(f"{m}: finished both ways {len(both)}/{len(on)}  "
              f"mean ticks shared={mean([on[s]['ticks'] for s in both])} "
              f"not shared={mean([off[s]['ticks'] for s in both])}  "
              f"sharing faster in {faster}, slower in {slower}, tied in {len(both) - faster - slower}  "
              f"mean msgs={mean([on[s]['messages'] for s in both])}  "
              f"replans shared={mean([on[s]['replans'] for s in both])} "
              f"not shared={mean([off[s]['replans'] for s in both])}  "
              f"waits shared={mean([on[s]['wait_ticks'] for s in both])} "
              f"not shared={mean([off[s]['wait_ticks'] for s in both])}")

    print("\n=== 4.2 SENSOR RADIUS x SHARING (random 20x30 d=0.25, mean over 20 maps) ===")
    for radius in sorted({r["radius"] for r in sensor}):
        on = {x["seed"]: x for x in sensor if x["radius"] == radius and x["sharing"]}
        off = {x["seed"]: x for x in sensor if x["radius"] == radius and not x["sharing"]}
        both = [k for k in on if on[k]["status"] == "done" and off[k]["status"] == "done"]
        faster = sum(on[k]["ticks"] < off[k]["ticks"] for k in both)
        slower = sum(on[k]["ticks"] > off[k]["ticks"] for k in both)
        print(f"radius={radius}  finished both {len(both)}/20  ticks shared={mean([on[k]['ticks'] for k in both])} "
              f"not shared={mean([off[k]['ticks'] for k in both])}  faster {faster} / slower {slower}  "
              f"replans shared={mean([on[k]['replans'] for k in both])} not shared={mean([off[k]['replans'] for k in both])}  "
              f"msgs={mean([on[k]['messages'] for k in both])}")


def main():
    plots = "--no-plots" not in sys.argv
    size, density = experiment_size(), experiment_density()
    robots, sharing = experiment_robots(), experiment_sharing()
    sensor = experiment_sensor()
    for name, rows in [("size", size), ("density", density), ("robots", robots),
                       ("sharing", sharing), ("sensor", sensor)]:
        write_csv(name, rows)
    summarize(size, density, robots, sharing, sensor)
    if plots:
        from experiment_plots import make_all_plots  # charts live in their own file
        make_all_plots(size, density, robots, sharing, sensor, OUT_DIR)


if __name__ == "__main__":
    main()

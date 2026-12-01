"""
simulation.py  --  a SIMPLE stand-in simulation so the visualizer has something
to animate (Member 1).

IMPORTANT: this is NOT the real robot logic. Member 3 owns partial
observability, sensor radius, map sharing and smart collision handling.
This placeholder gives robots FULL knowledge of the map and only does the bare
minimum: plan a path with the chosen algorithm, walk it one cell per tick, and
wait politely if the next cell is taken.

HOW MEMBER 3 PLUGS IN
---------------------
The visualizer only needs an object with this small interface, so Member 3 can
write their own class and pass it to the visualizer instead of BasicSimulation:

    sim.env                 Environment (the true map)
    sim.robots              list of robot views, each with:
                                .id (int, 1-based)  .pos (row, col)
                                .path  list of (row, col) still ahead (incl. current)
                                .trail list of cells already visited
                                .arrived (bool)
    sim.tick                int, number of steps taken so far
    sim.done                bool, True when every robot reached the rendezvous
    sim.stalled             bool, True if nothing can move any more
    sim.stats               dict of numbers shown in the side panel
    sim.step()              advance one tick
    sim.reset()             start over
  Optional (drawn only if present):
    sim.discovered          set of (row, col) obstacles the robots have found
    sim.known_cells         set of (row, col) the robots know about (fog of war)
    sim.sensor_radius       int, drawn as a ring around each robot
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from environment import Environment, Position
from heuristics import euclidean, manhattan, relaxed
from algorithms.astar import astar
from algorithms.gbfs import gbfs
from algorithms.weighted_astar import weighted_astar

# Names shown in the visualizer  ->  function. (Add SMA* here once it exists.)
ALGORITHMS = {
    "A*": astar,
    "Greedy": gbfs,
    "Weighted A*": weighted_astar,
}
HEURISTICS = {
    "Manhattan": manhattan,
    "Euclidean": euclidean,
    "Relaxed": relaxed,
}


def run_search(algo_name: str, grid, start, goal, heuristic, weight: float = 1.5):
    """
    Call a search algorithm and return just the path (list of cells) or None.

    The algorithms may return a bare path list (current main branch) or a
    SearchResult object with a .path attribute; this adapter accepts both so
    the visualizer keeps working whichever version the team ends up using.
    """
    fn = ALGORITHMS[algo_name]
    if algo_name == "Weighted A*":
        result = fn(grid, start, goal, heuristic, weight)
    else:
        result = fn(grid, start, goal, heuristic)
    return getattr(result, "path", result)


@dataclass
class RobotView:
    """What the visualizer needs to know about one robot."""
    id: int
    pos: Position
    path: List[Position] = field(default_factory=list)   # starts with the current cell
    trail: List[Position] = field(default_factory=list)  # cells visited so far
    arrived: bool = False
    blocked_ticks: int = 0                                # consecutive ticks it could not move


class BasicSimulation:
    """Full-knowledge robots walking planned paths; waits when blocked."""

    STALL_LIMIT = 12  # ticks with zero movement before we call it "stalled"

    def __init__(self, env: Environment, algorithm: str = "A*",
                 heuristic: str = "Manhattan", weight: float = 1.5):
        self.env = env
        self.algorithm = algorithm
        self.heuristic = heuristic
        self.weight = weight
        self.discovered: Set[Position] = set()  # unused here (full knowledge)
        self.reset()

    # ---- setup -----------------------------------------------------------
    def reset(self) -> None:
        self.tick = 0
        self.idle_ticks = 0
        self.total_moves = 0
        self.plan_ms = 0.0
        self.replans = 0
        self.robots = [RobotView(i + 1, p, trail=[p]) for i, p in enumerate(self.env.robot_starts)]
        for r in self.robots:
            if r.pos == self.env.rendezvous:
                r.arrived = True
            self._plan(r, self.env.grid)

    def _plan(self, robot: RobotView, grid) -> bool:
        """(Re)plan this robot's path from where it stands to the rendezvous."""
        t0 = time.perf_counter()
        path = run_search(self.algorithm, grid, robot.pos, self.env.rendezvous,
                          HEURISTICS[self.heuristic], self.weight)
        self.plan_ms += (time.perf_counter() - t0) * 1000
        if path:
            robot.path = list(path)
            return True
        return False

    # ---- one tick ---------------------------------------------------------
    def step(self) -> None:
        if self.done or self.stalled:
            return
        self.tick += 1
        goal = self.env.rendezvous
        active = [r for r in self.robots if not r.arrived]
        occupied = {r.pos for r in active}      # cells holding a robot at the START of the tick
        claimed: Set[Position] = set()          # cells a robot has moved into THIS tick
        moved_any = False

        for r in active:                        # lower id = higher priority
            if len(r.path) < 2:                 # no path (unreachable): nothing to do
                r.blocked_ticks += 1
                continue
            target = r.path[1]
            # Arriving at the rendezvous is always allowed (robots "merge" there).
            free = target == goal or (target not in occupied and target not in claimed)
            if free:
                if target != goal:
                    claimed.add(target)
                r.path.pop(0)
                r.pos = target
                r.trail.append(target)
                r.blocked_ticks = 0
                self.total_moves += 1
                moved_any = True
                if target == goal:
                    r.arrived = True
            else:
                r.blocked_ticks += 1
                # Blocked for a while? Re-plan treating the other robots as walls.
                if r.blocked_ticks >= 2:
                    temp = [row[:] for row in self.env.grid]
                    for o in active:
                        if o is not r and o.pos != goal:
                            temp[o.pos[0]][o.pos[1]] = 1
                    if self._plan(r, temp):
                        self.replans += 1

        self.idle_ticks = 0 if moved_any else self.idle_ticks + 1

    # ---- status -------------------------------------------------------------
    @property
    def done(self) -> bool:
        return all(r.arrived for r in self.robots)

    @property
    def stalled(self) -> bool:
        return (not self.done) and self.idle_ticks >= self.STALL_LIMIT

    @property
    def stats(self) -> Dict[str, object]:
        return {
            "Tick": self.tick,
            "Arrived": f"{sum(r.arrived for r in self.robots)}/{len(self.robots)}",
            "Total moves": self.total_moves,
            "Replans": self.replans,
            "Planning time": f"{self.plan_ms:.2f} ms",
        }

"""Robot's private knowledge and calls to Member 2's planners.

Unknown cells are optimistic (traversable) during planning. Only sensing or
received observations can reveal their actual contents. Coordinates everywhere
in this module are (row, col), matching Environment and the existing searches.
"""
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple
from environment import Environment, Position
from simulation import HEURISTICS, run_search

UNKNOWN = -1

Observation = Tuple[int, int]  


@dataclass
class Robot:
    id: int
    pos: Position
    rows: int
    cols: int
    sensor_radius: int = 2
    path: List[Position] = field(default_factory=list)
    trail: List[Position] = field(default_factory=list)
    arrived: bool = False
    blocked_ticks: int = 0
    planning_calls: int = 0
    local_map: List[List[int]] = field(init=False)
    observations: Dict[Position, Observation] = field(default_factory=dict, init=False)

    def __post_init__(self):
        if not isinstance(self.sensor_radius, int) or self.sensor_radius < 1:
            raise ValueError("sensor_radius has to be an integer of at least 1")
        self.local_map = [[UNKNOWN] * self.cols for _ in range(self.rows)]
        self.path = [self.pos]
        self.trail = [self.pos]

    def receive(self, updates: Dict[Position, Observation]) -> int:
        """Merge newer observations; return the number of changed map cells.

        Timestamps keep a stale peer report from undoing a more recent sensor
        observation, including when an obstacle has been added or removed.
        """
        changed = 0
        for pos, observation in updates.items():
            previous = self.observations.get(pos)
            if previous is not None and previous[1] >= observation[1]:
                continue
            value, _ = observation
            row, col = pos
            changed += self.local_map[row][col] != value
            self.local_map[row][col] = value
            self.observations[pos] = observation
        return changed

    def sense(self, env: Environment, tick: int) -> int:
        """Read only a Manhattan-radius neighbourhood from the true world.

        These are proximity sensors, not camera rays: there is no wall
        occlusion within the radius. Radius >= 1 ensures the next cardinal
        step is observed before movement. The planner never receives env.grid.
        """
        row, col = self.pos
        updates = {}
        for r in range(max(0, row - self.sensor_radius),
                       min(self.rows, row + self.sensor_radius + 1)):
            reach = self.sensor_radius - abs(r - row)
            for c in range(max(0, col - reach), min(self.cols, col + reach + 1)):
                updates[(r, c)] = (env.grid[r][c], tick)
        return self.receive(updates)

    def planning_grid(self, blocked: Iterable[Position] = ()) -> List[List[int]]:
        """Private optimistic map with temporary traffic reservations overlaid."""
        grid = [[int(value == 1) for value in row] for row in self.local_map]
        for row, col in blocked:
            if (row, col) != self.pos:
                grid[row][col] = 1
        return grid

    def plan(self, goal: Position, algorithm: str, heuristic: str,
             weight: float, blocked: Iterable[Position] = ()) -> bool:
        self.planning_calls += 1
        path = run_search(algorithm, self.planning_grid(blocked), self.pos,
                          goal, HEURISTICS[heuristic], weight)
        self.path = list(path) if path else [self.pos]
        return bool(path)

    def path_is_valid(self) -> bool:
        return (bool(self.path) and self.path[0] == self.pos
                and all(self.local_map[r][c] != 1 for r, c in self.path))

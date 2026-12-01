"""
environment.py  --  the "world" the robots live in (Member 1).

INTUITION
---------
The robots need a map. The map comes from a text file in the format given in
the assignment handout. That format uses CARTESIAN coordinates (x, y) with y
pointing UP, but the search algorithms in algorithms/ use (row, col) with row 0
at the TOP (like a list of lists). Mixing those two silently is the classic
source of "my robot walks into a wall" bugs.

So the rule is: we convert ONCE, here, inside the parser. Everything else in
the project (algorithms, robots, visualizer) only ever sees (row, col).

CONVENTIONS (tell the whole team!)
----------------------------------
  * grid[row][col]      0 = free, 1 = obstacle
  * position            (row, col) tuple, row 0 = TOP line of the map file
  * file "x y"          x = column, y = height measured from the BOTTOM
                        ->  col = x,   row = rows - 1 - y
  * first file line     "rows cols"  (the handout's "8 10" = 8 lines of 10 cells)

HANDOUT INPUT FORMAT (comments after // are ignored)
----------------------------------------------------
    8 10            // rows cols
    2               // N robots
    2 1             // robot 1 start (x y)
    8 2             // robot 2 start (x y)
    4 7             // rendezvous point R (x y)
    1000000001      // the grid, TOP line first (y = rows-1 ... y = 0)
    ...
"""

import random
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

Position = Tuple[int, int]  # (row, col)

# The four moves (same as algorithms/): up, down, left, right
_MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class MapFormatError(ValueError):
    """Raised when a map file is malformed. The message says what is wrong."""


# --------------------------------------------------------------------------
# The Environment object
# --------------------------------------------------------------------------
@dataclass
class Environment:
    """
    One map: the true (ground-truth) grid, where each robot starts, and the
    rendezvous point. Robots do NOT get to see this whole grid at once -- that
    is Member 3's partial-observability job -- but the simulator and the
    visualizer use it as the "truth".
    """
    rows: int
    cols: int
    grid: List[List[int]]            # grid[row][col], 0 free / 1 obstacle
    robot_starts: List[Position]     # one (row, col) per robot
    rendezvous: Position             # (row, col) where everybody must meet
    name: str = ""                   # shown in the visualizer title

    def __post_init__(self):
        self.validate()

    # ---- basic queries ----------------------------------------------------
    @property
    def num_robots(self) -> int:
        return len(self.robot_starts)

    def in_bounds(self, pos: Position) -> bool:
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_free(self, pos: Position) -> bool:
        return self.in_bounds(pos) and self.grid[pos[0]][pos[1]] == 0

    def obstacle_density(self) -> float:
        """Fraction of cells that are obstacles (useful for the experiments)."""
        walls = sum(sum(row) for row in self.grid)
        return walls / (self.rows * self.cols)

    def copy_grid(self) -> List[List[int]]:
        """A private copy of the grid (robots/algorithms may want to modify one)."""
        return [row[:] for row in self.grid]

    def with_robots(self, n: int) -> "Environment":
        """Same map but only the first n robots (for the 1/2/3/4-robot scenarios)."""
        if not (1 <= n <= self.num_robots):
            raise ValueError(f"n must be between 1 and {self.num_robots}, got {n}")
        return Environment(self.rows, self.cols, self.copy_grid(),
                           self.robot_starts[:n], self.rendezvous, self.name)

    # ---- coordinate conversion (the ONLY place this happens) ---------------
    def to_cartesian(self, pos: Position) -> Tuple[int, int]:
        """(row, col) -> handout (x, y). Handy for printing / Gemini prompts."""
        row, col = pos
        return col, self.rows - 1 - row

    def from_cartesian(self, x: int, y: int) -> Position:
        """Handout (x, y) -> (row, col)."""
        return self.rows - 1 - y, x

    # ---- validation ---------------------------------------------------------
    def validate(self) -> None:
        """Fail early, with a readable message, on any inconsistent map."""
        if self.rows < 1 or self.cols < 1:
            raise MapFormatError("map must have at least 1 row and 1 column")
        if len(self.grid) != self.rows or any(len(r) != self.cols for r in self.grid):
            raise MapFormatError(
                f"grid is not {self.rows} rows x {self.cols} cols "
                f"(the first line of the file is 'rows cols')")
        if any(v not in (0, 1) for row in self.grid for v in row):
            raise MapFormatError("grid may only contain 0 (free) and 1 (obstacle)")
        if len(set(self.robot_starts)) != len(self.robot_starts):
            raise MapFormatError("robots must start at different positions")
        for i, p in enumerate(self.robot_starts, start=1):
            if not self.is_free(p):
                raise MapFormatError(
                    f"robot {i} start {p} (row, col) is outside the map or on an obstacle")
        if not self.is_free(self.rendezvous):
            raise MapFormatError(
                f"rendezvous {self.rendezvous} (row, col) is outside the map or on an obstacle")

    # ---- writing back to the handout format ---------------------------------
    def to_text(self) -> str:
        """Serialise in the handout format (round-trips with parse_environment)."""
        lines = [f"{self.rows} {self.cols}   // rows cols",
                 f"{self.num_robots}   // number of robots"]
        for i, p in enumerate(self.robot_starts, start=1):
            x, y = self.to_cartesian(p)
            lines.append(f"{x} {y}   // robot {i} start (x y)")
        x, y = self.to_cartesian(self.rendezvous)
        lines.append(f"{x} {y}   // rendezvous point R (x y)")
        for r in range(self.rows):
            lines.append("".join(str(v) for v in self.grid[r]) +
                         f"   // y = {self.rows - 1 - r}")
        return "\n".join(lines) + "\n"

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_text())


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def parse_environment(text: str, name: str = "") -> Environment:
    """
    Parse the handout format from a string.

    Step by step: strip '//' comments and blank lines, then read in order
    dimensions -> N -> N robot starts -> rendezvous -> `rows` grid lines.
    """
    # 1. Drop comments / blank lines so only real data lines remain.
    lines = []
    for raw in text.splitlines():
        line = raw.split("//")[0].strip()
        if line:
            lines.append(line)

    def ints(line: str, count: int, what: str) -> List[int]:
        parts = line.split()
        if len(parts) != count:
            raise MapFormatError(f"{what}: expected {count} numbers, got '{line}'")
        try:
            return [int(p) for p in parts]
        except ValueError:
            raise MapFormatError(f"{what}: not a number in '{line}'")

    if len(lines) < 3:
        raise MapFormatError("file is too short (need dimensions, N, ... grid)")

    # 2. Dimensions and robot count.
    rows, cols = ints(lines[0], 2, "dimensions line")
    (n,) = ints(lines[1], 1, "robot-count line")
    expected = 2 + n + 1 + rows
    if len(lines) != expected:
        raise MapFormatError(
            f"expected {expected} data lines for {rows} rows and {n} robots, got {len(lines)}")

    # 3. Robot starts and rendezvous are Cartesian (x, y); convert to (row, col) ONCE.
    def to_rc(x: int, y: int) -> Position:
        return rows - 1 - y, x

    starts = [to_rc(*ints(lines[2 + i], 2, f"robot {i + 1} start")) for i in range(n)]
    rendezvous = to_rc(*ints(lines[2 + n], 2, "rendezvous line"))

    # 4. The grid: top line first. Allow '1000' or '1 0 0 0' by removing spaces.
    grid = []
    for i, line in enumerate(lines[3 + n:]):
        cells = line.replace(" ", "")
        if any(ch not in "01" for ch in cells):
            raise MapFormatError(f"grid line {i + 1} has characters other than 0/1: '{line}'")
        grid.append([int(ch) for ch in cells])

    return Environment(rows, cols, grid, starts, rendezvous, name)


def load_environment(path: str) -> Environment:
    """Read a map file from disk."""
    import os
    with open(path) as f:
        return parse_environment(f.read(), name=os.path.splitext(os.path.basename(path))[0])


# --------------------------------------------------------------------------
# Helpers for scenarios / experiments (used by Member 4's benchmarks)
# --------------------------------------------------------------------------
def reachable_from(grid: List[List[int]], source: Position) -> set:
    """All free cells reachable from `source` (plain BFS). Used to keep maps solvable."""
    rows, cols = len(grid), len(grid[0])
    seen = {source}
    queue = deque([source])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _MOVES:
            n = (r + dr, c + dc)
            if (0 <= n[0] < rows and 0 <= n[1] < cols
                    and grid[n[0]][n[1]] == 0 and n not in seen):
                seen.add(n)
                queue.append(n)
    return seen


def generate_random(rows: int, cols: int, density: float, n_robots: int,
                    seed: Optional[int] = None, max_tries: int = 200) -> Environment:
    """
    Random map with the given obstacle density that is GUARANTEED solvable:
    every robot start can reach the rendezvous point.

    Idea: scatter obstacles, pick the rendezvous on a free cell, flood-fill from
    it, and only pick robot starts from the flood-filled (reachable) cells.
    A fixed `seed` gives the same map every time -> reproducible experiments.
    """
    rng = random.Random(seed)
    for _ in range(max_tries):
        grid = [[1 if rng.random() < density else 0 for _ in range(cols)]
                for _ in range(rows)]
        free = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == 0]
        if not free:
            continue
        goal = rng.choice(free)
        reach = sorted(reachable_from(grid, goal) - {goal})
        if len(reach) < n_robots:
            continue  # goal is boxed in; draw a new map
        starts = rng.sample(reach, n_robots)
        return Environment(rows, cols, grid, starts, goal,
                           name=f"random_{rows}x{cols}_d{density}_s{seed}")
    raise ValueError("could not generate a solvable map; lower the density")
